//! Compiles a candidate and a baseline WGSL kernel, checks the candidate against an f64
//! reference, and times both alternately in one process, so that GPU clocks and machine load
//! disturb them alike. Each binary supplies one kernel's bindings, data and reference.

use std::process::exit;

const WARM_UP_US: f64 = 60_000.0;
const PASS_US: f64 = 2_500.0;
const ROUNDS: usize = 60;

pub enum Buffer {
    Input(Vec<f32>),
    /// The one buffer the kernel writes, in f32 values.
    Output(usize),
    Uniform(Vec<u32>),
}

pub struct Side {
    pub path: String,
    pub groups: u32,
}

pub fn fail(msg: &str) -> ! {
    let msg: String = msg.replace(['"', '\\'], "'").replace(['\n', '\t'], " ").chars().take(1200).collect();
    println!("{{\"ok\": false, \"error\": \"{msg}\"}}");
    exit(0)
}

pub fn ramp(n: usize, scale: f32, bias: f32, seed: u32) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / (1u32 << 24) as f32 - 0.5) * scale + bias
        })
        .collect()
}

/// `rows` x `cols`, contiguous in the second axis, moved to start at `offset` with strides
/// `row_s` and `col_s`. The gaps are NaN, so that reading one shows.
pub fn place(v: &[f32], rows: usize, cols: usize, offset: usize, row_s: usize, col_s: usize) -> Vec<f32> {
    let mut out = vec![f32::NAN; offset + (rows - 1) * row_s + (cols - 1) * col_s + 1];
    for i in 0..rows {
        for j in 0..cols {
            out[offset + i * row_s + j * col_s] = v[i * cols + j];
        }
    }
    out
}

fn bytes<T: Copy, const N: usize>(v: &[T], f: impl Fn(T) -> [u8; N]) -> Vec<u8> {
    v.iter().flat_map(|x| f(*x)).collect()
}

struct Gpu {
    device: wgpu::Device,
    queue: wgpu::Queue,
    layout: wgpu::BindGroupLayout,
    group: wgpu::BindGroup,
    output: wgpu::Buffer,
    queries: wgpu::QuerySet,
    resolve: wgpu::Buffer,
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    groups: u32,
}

impl Gpu {
    fn new(buffers: &[Buffer]) -> Gpu {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .unwrap_or_else(|e| fail(&format!("adapter: {e}")));
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: wgpu::Features::TIMESTAMP_QUERY,
            ..Default::default()
        }))
        .unwrap_or_else(|e| fail(&format!("device: {e}")));

        let entries: Vec<wgpu::BindGroupLayoutEntry> = buffers
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupLayoutEntry {
                binding: i as u32,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: match b {
                        Buffer::Uniform(_) => wgpu::BufferBindingType::Uniform,
                        Buffer::Input(_) => wgpu::BufferBindingType::Storage { read_only: true },
                        Buffer::Output(_) => wgpu::BufferBindingType::Storage { read_only: false },
                    },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        let layout = device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries: &entries });

        let made: Vec<wgpu::Buffer> = buffers
            .iter()
            .map(|b| {
                let (data, usage) = match b {
                    Buffer::Input(v) => (bytes(v, f32::to_le_bytes), wgpu::BufferUsages::STORAGE),
                    Buffer::Uniform(v) => (bytes(v, u32::to_le_bytes), wgpu::BufferUsages::UNIFORM),
                    Buffer::Output(n) => {
                        (vec![0; n * 4], wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC)
                    }
                };
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: data.len() as u64,
                    usage: usage | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                queue.write_buffer(&buffer, 0, &data);
                buffer
            })
            .collect();
        let at = buffers.iter().position(|b| matches!(b, Buffer::Output(_))).expect("an output");
        let output = made[at].clone();
        let bound: Vec<wgpu::BindGroupEntry> = made
            .iter()
            .enumerate()
            .map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &layout,
            entries: &bound,
        });
        let queries = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: None,
            ty: wgpu::QueryType::Timestamp,
            count: 2,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        Gpu { device, queue, layout, group, output, queries, resolve }
    }

    fn compile(&self, side: &Side, entry: &str) -> Result<Kernel, String> {
        let source = std::fs::read_to_string(&side.path).map_err(|e| e.to_string())?;
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("kernel"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = self.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None,
            bind_group_layouts: &[Some(&self.layout)],
            immediate_size: 0,
        });
        let pipeline = self.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: Some(&layout),
            module: &module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        });
        match pollster::block_on(scope.pop()) {
            Some(e) => {
                // wgpu keeps a parse error's text and position out of the validation error.
                let info = pollster::block_on(module.get_compilation_info());
                let messages: Vec<String> = info
                    .messages
                    .iter()
                    .map(|m| match &m.location {
                        Some(at) => format!("line {}:{}: {}", at.line_number, at.line_position, m.message),
                        None => m.message.clone(),
                    })
                    .collect();
                Err(format!("compile: {} {e}", messages.join("; ")))
            }
            None => Ok(Kernel { pipeline, groups: side.groups }),
        }
    }

    fn read(&self, source: &wgpu::Buffer, mut enc: wgpu::CommandEncoder) -> Vec<u8> {
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: source.size(),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        enc.copy_buffer_to_buffer(source, 0, &staging, 0, source.size());
        self.queue.submit([enc.finish()]);
        let slice = staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap_or_else(|e| fail(&format!("map: {e}"))));
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap_or_else(|e| fail(&format!("poll: {e}")));
        slice.get_mapped_range().unwrap_or_else(|e| fail(&format!("map: {e}"))).to_vec()
    }

    fn result(&self, kernel: &Kernel) -> Vec<f32> {
        // A kernel that skips part of the output must not inherit the right answer.
        self.queue.write_buffer(&self.output, 0, &vec![0xFF; self.output.size() as usize]);
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let mut enc = self.device.create_command_encoder(&Default::default());
        self.encode(&mut enc, kernel, 1, None);
        let data = self.read(&self.output, enc);
        if let Some(e) = pollster::block_on(scope.pop()) {
            fail(&format!("dispatch: {e}"));
        }
        data.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
    }

    fn encode(
        &self,
        enc: &mut wgpu::CommandEncoder,
        kernel: &Kernel,
        reps: usize,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites>,
    ) {
        let mut pass =
            enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes });
        pass.set_pipeline(&kernel.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        for _ in 0..reps {
            pass.dispatch_workgroups(kernel.groups, 1, 1);
        }
    }

    /// Microseconds per dispatch, over `reps` of them in one pass.
    fn time(&self, kernel: &Kernel, reps: usize) -> f64 {
        let mut enc = self.device.create_command_encoder(&Default::default());
        let stamps = wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(0),
            end_of_pass_write_index: Some(1),
        };
        self.encode(&mut enc, kernel, reps, Some(stamps));
        enc.resolve_query_set(&self.queries, 0..2, &self.resolve, 0);
        let data = self.read(&self.resolve, enc);
        let at = |i: usize| u64::from_le_bytes(data[i..i + 8].try_into().unwrap());
        at(8).saturating_sub(at(0)) as f64 * self.queue.get_timestamp_period() as f64 / 1e3 / reps as f64
    }
}

/// Checks `candidate`, and unless `check_only` times it against `baseline`. Prints one JSON line.
/// `reference` covers the whole output buffer; a NaN marks an element that must stay untouched.
pub fn compare(
    entry: &str,
    buffers: &[Buffer],
    candidate: &Side,
    baseline: &Side,
    reference: &[f64],
    tolerance: f64,
    check_only: bool,
) {
    let gpu = Gpu::new(buffers);
    let error = |kernel: &Kernel| {
        gpu.result(kernel).iter().zip(reference).fold(0f64, |worst, (g, r)| {
            let intact = r.is_nan() && g.to_bits() == u32::MAX;
            match (r.is_nan(), g.is_finite()) {
                (true, _) if intact => worst,
                (false, true) => worst.max((*g as f64 - r).abs()),
                _ => f64::INFINITY,
            }
        })
    };
    let cand = gpu.compile(candidate, entry).unwrap_or_else(|e| fail(&e));
    let base = gpu.compile(baseline, entry).unwrap_or_else(|e| fail(&format!("BASELINE {e}")));
    let base_error = error(&base);
    if base_error > tolerance {
        fail(&format!("BASELINE is off by {base_error:.3e}: the harness no longer matches tract"));
    }
    let max_abs_err = error(&cand);
    if max_abs_err > tolerance {
        fail(&format!(
            "wrong result: max_abs_err {max_abs_err:.3e}, allowed {tolerance:.0e} (inf: an output is not \
             finite, or an element outside the result was written)"
        ));
    }

    if check_only {
        println!("{{\"ok\": true, \"max_abs_err\": {max_abs_err:.3e}}}");
        return;
    }

    let reps_for = |kernel: &Kernel| (PASS_US / gpu.time(kernel, 20).max(0.05)).ceil().clamp(4.0, 4000.0) as usize;
    let mut reps = [reps_for(&cand), reps_for(&base)];
    let mut warm = 0.0;
    while warm < WARM_UP_US {
        for (kernel, reps) in [(&cand, reps[0]), (&base, reps[1])] {
            warm += (gpu.time(kernel, reps) * reps as f64).max(100.0);
        }
    }
    reps = [reps_for(&cand), reps_for(&base)];
    let mut best = [f64::INFINITY; 2];
    for round in 0..ROUNDS {
        for turn in 0..2 {
            let who = (round + turn) % 2;
            best[who] = best[who].min(gpu.time([&cand, &base][who], reps[who]));
        }
    }
    println!(
        "{{\"ok\": true, \"max_abs_err\": {max_abs_err:.3e}, \"us_candidate\": {:.3}, \"us_baseline\": {:.3}}}",
        best[0], best[1]
    );
}
