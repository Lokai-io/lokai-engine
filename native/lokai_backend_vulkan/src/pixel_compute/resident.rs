//! Resident compute trial. Host-visible mailboxes, explicit spill and device-local
//! storage stay distinct even when a driver exposes resizable BAR memory.
use super::{vk, Buffer, Gpu, Pipeline, Program, Result};
use serde_json::{json, Value};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Placement {
    Device,
    System,
    Mailbox,
    Staging,
}

#[derive(Clone, Copy)]
pub struct Slot(usize);
#[derive(Clone, Copy)]
pub struct Kernel(usize);
#[derive(Clone, Copy)]
pub struct Graph(usize);

pub struct Dispatch(pub Kernel, pub [Slot; 5], pub usize);

/// Own all descriptor dependencies for the lifetime of the recorded commands.
pub struct Arena {
    gpu: Option<Gpu>,
    limits: [u64; 2],
    used: [u64; 2],
    buffers: Vec<(Buffer, Placement)>,
    kernels: Vec<Pipeline>,
    graphs: Vec<Program>,
    uploaded: usize,
    staging_size: usize,
    staging: Option<Slot>,
    failed: bool,
}

/// A batch is a set of consecutive rows from every column of a planar
/// buffer. Each copy starts at the same row within its destination column.
struct PlaneUpload {
    rows: usize,
    blocks: usize,
    words: usize,
    stride: usize,
    batch: usize,
    bytes: usize,
}

impl PlaneUpload {
    fn new(rows: usize, blocks: usize, words: usize, staging: usize) -> Result<Self> {
        if rows == 0 || rows % 64 != 0 || blocks == 0 || words == 0 {
            return Err("invalid plane upload".into());
        }
        let stride = words
            .checked_mul(4)
            .and_then(|n| n.checked_add(2))
            .and_then(|n| n.checked_mul(blocks))
            .ok_or("plane stride overflow")?;
        let bytes = rows.checked_mul(stride).ok_or("plane size overflow")?;
        let batch = (staging / stride) / 64 * 64;
        if batch == 0 {
            return Err("plane tile exceeds staging capacity".into());
        }
        Ok(Self {
            rows,
            blocks,
            words,
            stride,
            batch,
            bytes,
        })
    }

    fn regions(&self, start: usize, count: usize, out: &mut Vec<vk::BufferCopy>) {
        out.clear();
        let (mut base, mut src) = (0usize, 0usize);
        for (columns, width) in [(self.blocks, 2usize), (self.blocks * self.words, 4usize)] {
            for _ in 0..columns {
                out.push(
                    vk::BufferCopy::default()
                        .src_offset(src as u64)
                        .dst_offset((base + start * width) as u64)
                        .size((count * width) as u64),
                );
                base += self.rows * width;
                src += count * width;
            }
        }
        debug_assert_eq!(src, count * self.stride);
        debug_assert_eq!(base, self.bytes);
    }
}

fn select_memory(
    props: &vk::PhysicalDeviceMemoryProperties,
    mask: u32,
    placement: Placement,
) -> Option<usize> {
    use vk::MemoryPropertyFlags as Flags;
    (0..props.memory_type_count as usize)
        .filter(|&i| mask & (1u32 << i) != 0)
        .filter_map(|i| {
            let ty = props.memory_types[i];
            let f = ty.property_flags;
            let local = f.contains(Flags::DEVICE_LOCAL);
            let visible = f.contains(Flags::HOST_VISIBLE);
            let cached = f.contains(Flags::HOST_CACHED);
            let coherent = f.contains(Flags::HOST_COHERENT);
            if f.intersects(Flags::PROTECTED | Flags::LAZILY_ALLOCATED) {
                return None;
            }
            let score = match placement {
                Placement::Device if local => u8::from(!visible),
                Placement::System if visible && !local => 2 * u8::from(cached) + u8::from(coherent),
                Placement::Mailbox | Placement::Staging if visible => {
                    4 * u8::from(!local) + 2 * u8::from(coherent) + u8::from(cached)
                }
                _ => return None,
            };
            Some((score, props.memory_heaps[ty.heap_index as usize].size, i))
        })
        .max()
        .map(|x| x.2)
}

impl Gpu {
    unsafe fn create_graph_buffer(&self, size: usize, placement: Placement) -> Result<vk::Buffer> {
        if size == 0 || size % 4 != 0 || size > self.limits.max_storage_buffer_range as usize {
            return Err("Vulkan graph requires aligned, addressable storage".into());
        }
        let usage = match placement {
            Placement::Staging => vk::BufferUsageFlags::TRANSFER_SRC,
            Placement::Device | Placement::System => {
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST
            }
            _ => vk::BufferUsageFlags::STORAGE_BUFFER,
        };
        let handle = self.device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(usage)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        Ok(handle)
    }

    unsafe fn allocate_graph_buffer(
        &mut self,
        size: usize,
        placement: Placement,
        remaining: [u64; 2],
    ) -> Result<Buffer> {
        let handle = self.create_graph_buffer(size, placement)?;
        let mut allocated = None;
        let result = (|| -> Result<Buffer> {
            let req = self.device.get_buffer_memory_requirements(handle);
            if self
                .live
                .checked_add(self.imported_live)
                .and_then(|b| b.checked_add(req.size))
                .is_none_or(|b| b > self.owned_memory_bound)
            {
                return Err("Vulkan graph exceeds the admitted memory budget".into());
            }
            let ty = select_memory(&self.memory, req.memory_type_bits, placement)
                .ok_or("requested Vulkan placement unavailable")?;
            let local = self.memory.memory_types[ty]
                .property_flags
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
            let pool = usize::from(!local);
            if req.size > remaining[pool] {
                return Err(format!(
                    "Vulkan {} allocation requires {} bytes, {} left",
                    if local { "device-local" } else { "nonlocal" },
                    req.size,
                    remaining[pool]
                )
                .into());
            }
            let memory = self.device.allocate_memory(
                &vk::MemoryAllocateInfo::default()
                    .allocation_size(req.size)
                    .memory_type_index(ty as u32),
                None,
            )?;
            allocated = Some(memory);
            self.device.bind_buffer_memory(handle, memory, 0)?;
            let mapped = match placement {
                Placement::Staging | Placement::Mailbox => self
                    .device
                    .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())?
                    .cast::<u8>(),
                _ => std::ptr::null_mut(),
            };
            self.live += req.size;
            self.peak = self.peak.max(self.live);
            Ok(Buffer {
                handle,
                memory,
                mapped,
                size,
                allocated: req.size,
                memory_flags: self.memory.memory_types[ty].property_flags.as_raw(),
                external: false,
            })
        })();
        if result.is_err() {
            self.device.destroy_buffer(handle, None);
            if let Some(memory) = allocated {
                self.device.free_memory(memory, None);
            }
        }
        result
    }

    unsafe fn stage_copy(
        &self,
        from: &Buffer,
        to: &Buffer,
        offset: usize,
        bytes: &[u8],
    ) -> Result<()> {
        if bytes.len() > from.size
            || offset.checked_add(bytes.len()).is_none_or(|e| e > to.size)
            || !offset.is_multiple_of(4)
            || !bytes.len().is_multiple_of(4)
        {
            return Err("invalid upload range".into());
        }
        self.stage_ranges(
            from,
            to,
            bytes,
            &[vk::BufferCopy::default()
                .dst_offset(offset as u64)
                .size(bytes.len() as u64)],
        )
    }

    unsafe fn stage_ranges(
        &self,
        from: &Buffer,
        to: &Buffer,
        bytes: &[u8],
        regions: &[vk::BufferCopy],
    ) -> Result<()> {
        if regions.is_empty()
            || regions.len() > u32::MAX as usize
            || bytes.len() > from.size
            || regions.iter().any(|r| {
                r.size == 0
                    || (r.src_offset | r.dst_offset | r.size) % 4 != 0
                    || r.src_offset
                        .checked_add(r.size)
                        .is_none_or(|e| e > bytes.len() as u64)
                    || r.dst_offset
                        .checked_add(r.size)
                        .is_none_or(|e| e > to.size as u64)
            })
        {
            return Err("invalid staging payload".into());
        }
        self.write_bytes(from, bytes);
        self.flush(from)?;
        let cmd = self.device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(self.commands)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        let result = (|| -> Result<()> {
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            self.device
                .cmd_copy_buffer(cmd, from.handle, to.handle, regions);
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)],
                &[],
                &[],
            );
            self.device.end_command_buffer(cmd)?;
            self.device.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&[cmd])],
                vk::Fence::null(),
            )?;
            // Loading only. Replays never stage weights or wait on this path.
            self.device.queue_wait_idle(self.queue)?;
            Ok(())
        })();
        self.device.free_command_buffers(self.commands, &[cmd]);
        result
    }
}

fn selected_profile(inventory: &Value) -> Result<Value> {
    let rows = inventory["devices"].as_array().ok_or("missing Vulkan inventory")?;
    let selected = rows.iter().find(|d| d["selected"] == true).ok_or("no selected device")?;
    let name = selected["name"].as_str().filter(|n| !n.is_empty()).ok_or("missing device name")?;
    let mut profile = serde_json::Map::new();
    for field in ["name", "vendor", "device_id", "type", "driver", "api", "memory_heaps",
                  "compute_queue_family", "max_storage_buffer_range", "max_memory_allocation_count"] {
        profile.insert(field.into(), selected.get(field).filter(|v| !v.is_null())
            .ok_or("missing device property")?.clone());
    }
    profile.insert("name_matches".into(), json!(rows.iter().filter(|d| d["name"] == name).count()));
    Ok(Value::Object(profile))
}

impl Arena {
    pub fn new(local_bytes: u64, nonlocal_bytes: u64, staging_size: usize) -> Result<Self> {
        Self::new_on(local_bytes, nonlocal_bytes, staging_size, None)
    }

    /// Explicit selectors are per arena, not a mutation of process-wide state.
    pub fn new_on(
        local_bytes: u64,
        nonlocal_bytes: u64,
        staging_size: usize,
        name: Option<&str>,
    ) -> Result<Self> {
        let budget = local_bytes
            .checked_add(nonlocal_bytes)
            .ok_or("memory plan overflow")?;
        if staging_size == 0 || staging_size % 4 != 0 {
            return Err("invalid staging size".into());
        }
        // This arena accepts portable shaders; integer-dot programs use the
        // existing integer-dot owner, which still requires that feature.
        let gpu = unsafe {
            match name {
                Some(name) if name.trim().is_empty() => {
                    return Err("missing Vulkan device name".into())
                }
                Some(name) => Gpu::new_on_device(budget, false, Some(name.trim()))?,
                None => Gpu::new_for_kernels(budget, false)?,
            }
        };
        Ok(Self {
            gpu: Some(gpu),
            limits: [local_bytes, nonlocal_bytes],
            used: [0; 2],
            buffers: Vec::new(),
            kernels: Vec::new(),
            graphs: Vec::new(),
            uploaded: 0,
            staging_size,
            staging: None,
            failed: false,
        })
    }

    fn gpu(&self) -> &Gpu {
        self.gpu.as_ref().unwrap()
    }

    /// Stable facts for a selected adapter. No volatile free-memory readings or
    /// machine-local identifiers enter the hardware identity.
    pub fn device_profile(&self) -> Result<Value> {
        selected_profile(&self.gpu().inventory)
    }

    pub fn stats(&self) -> Value {
        let gpu = self.gpu();
        let mut local = 0u64;
        let mut nonlocal = 0u64;
        let mut local_visible = 0u64;
        for (b, _) in &self.buffers {
            let flags = vk::MemoryPropertyFlags::from_raw(b.memory_flags);
            if flags.contains(vk::MemoryPropertyFlags::DEVICE_LOCAL) {
                local += b.allocated;
                if flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
                    local_visible += b.allocated;
                }
            } else {
                nonlocal += b.allocated;
            }
        }
        json!({
            "device": gpu.inventory["selected_name"],
            "requires_integer_dot":gpu.inventory["requires_integer_dot"],
            "device_local_bytes": local, "nonlocal_bytes": nonlocal,
            "device_local_host_visible_bytes": local_visible,
            "uploaded_bytes": self.uploaded, "peak_bytes": gpu.peak,
            "admitted_bytes": gpu.owned_memory_bound,
            "local_limit":self.limits[0], "nonlocal_limit":self.limits[1],
            "graphs": self.graphs.len(), "buffers": self.buffers.len(),
            "kernels": self.kernels.len()
        })
    }

    fn requirement(&self, bytes: usize, placement: Placement) -> Result<Option<(usize, u64)>> {
        let gpu = self.gpu();
        let req = unsafe {
            let handle = gpu.create_graph_buffer(bytes, placement)?;
            let req = gpu.device.get_buffer_memory_requirements(handle);
            gpu.device.destroy_buffer(handle, None);
            req
        };
        let Some(ty) = select_memory(&gpu.memory, req.memory_type_bits, placement) else {
            return Ok(None);
        };
        let local = gpu.memory.memory_types[ty]
            .property_flags
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        let pool = usize::from(!local);
        if req.size == 0 {
            return Err("invalid memory requirement".into());
        }
        Ok(Some((pool, req.size)))
    }

    /// Determine how many identical new buffers fit after existing allocations.
    /// Ask the driver for the rounded size; heap size alone is not available memory.
    pub fn fit(&self, bytes: usize, placement: Placement) -> Result<usize> {
        self.fit_groups(&[], &[(bytes, placement)])
    }

    /// Dry-run a fixed working set and a repeated group (e.g. one transformer
    /// layer). Includes driver padding and memory types, not free-memory claims.
    pub fn fit_groups(
        &self,
        fixed: &[(usize, Placement)],
        group: &[(usize, Placement)],
    ) -> Result<usize> {
        if group.is_empty() {
            return Err("empty buffer group".into());
        }
        let mut remaining = [
            self.limits[0] - self.used[0],
            self.limits[1] - self.used[1],
            u64::from(self.gpu().limits.max_memory_allocation_count)
                .saturating_sub(self.buffers.len() as u64),
        ];
        let mut recurring = [0u64; 3];
        for &(bytes, placement) in fixed {
            let Some((pool, size)) = self.requirement(bytes, placement)? else {
                return Ok(0);
            };
            let Some(next) = remaining[pool].checked_sub(size) else {
                return Ok(0);
            };
            remaining[pool] = next;
        }
        remaining[2] = remaining[2].saturating_sub(fixed.len() as u64);
        for &(bytes, placement) in group {
            let Some((pool, size)) = self.requirement(bytes, placement)? else {
                return Ok(0);
            };
            recurring[pool] = recurring[pool]
                .checked_add(size)
                .ok_or("buffer group overflow")?;
        }
        recurring[2] = group.len() as u64;
        Ok(repeated_fit(remaining, recurring))
    }

    pub fn allocate(&mut self, bytes: usize, placement: Placement) -> Result<Slot> {
        if self.buffers.len() >= self.gpu().limits.max_memory_allocation_count as usize {
            return Err("Vulkan allocation count exhausted".into());
        }
        let buffer = unsafe {
            self.gpu.as_mut().unwrap().allocate_graph_buffer(
                bytes,
                placement,
                [self.limits[0] - self.used[0], self.limits[1] - self.used[1]],
            )?
        };
        let local = vk::MemoryPropertyFlags::from_raw(buffer.memory_flags)
            .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL);
        self.used[usize::from(!local)] += buffer.allocated;
        let id = Slot(self.buffers.len());
        self.buffers.push((buffer, placement));
        if placement == Placement::Mailbox {
            unsafe {
                self.gpu().clear(&self.buffers[id.0].0)?;
            }
        }
        Ok(id)
    }

    pub fn upload(&mut self, slices: &[&[u8]]) -> Result<Slot> {
        self.upload_to(slices, Placement::Device)
    }

    /// Encode in bounded row batches and copy to the same device layout
    /// as a whole-matrix upload. The first field per block is two bytes;
    /// each subsequent word is four. No model-sized host transpose.
    pub fn upload_planes<F>(
        &mut self,
        rows: usize,
        blocks: usize,
        words: usize,
        placement: Placement,
        mut encode: F,
    ) -> Result<Slot>
    where
        F: FnMut(usize, usize) -> Result<Vec<u8>>,
    {
        if !matches!(placement, Placement::Device | Placement::System) {
            return Err("weight upload requires device or system storage".into());
        }
        let plan = PlaneUpload::new(rows, blocks, words, self.staging_size)?;
        let from = self.staging_slot()?;
        let to = self.allocate(plan.bytes, placement)?;
        let mut regions = Vec::new();
        for start in (0..rows).step_by(plan.batch) {
            let count = plan.batch.min(rows - start);
            let data = encode(start, count)?;
            if data.len() != count * plan.stride {
                return Err("incomplete packed upload".into());
            }
            plan.regions(start, count, &mut regions);
            unsafe {
                self.gpu().stage_ranges(
                    &self.buffers[from.0].0,
                    &self.buffers[to.0].0,
                    &data,
                    &regions,
                )?;
            }
        }
        self.uploaded += plan.bytes;
        Ok(to)
    }

    fn staging_slot(&mut self) -> Result<Slot> {
        if let Some(id) = self.staging {
            return Ok(id);
        }
        let id = self.allocate(self.staging_size, Placement::Staging)?;
        self.staging = Some(id);
        Ok(id)
    }

    /// One upload at graph construction, never a per-dispatch staging copy.
    pub fn upload_to(&mut self, slices: &[&[u8]], placement: Placement) -> Result<Slot> {
        if !matches!(placement, Placement::Device | Placement::System) {
            return Err("weight upload requires device or system storage".into());
        }
        let bytes = slices
            .iter()
            .try_fold(0usize, |n, b| {
                if b.len() % 4 != 0 {
                    None
                } else {
                    n.checked_add(b.len())
                }
            })
            .ok_or("unaligned or excessive upload")?;
        let from = self.staging_slot()?;
        let to = self.allocate(bytes, placement)?;
        let mut offset = 0;
        for part in slices {
            for chunk in part.chunks(self.staging_size) {
                unsafe {
                    self.gpu().stage_copy(
                        &self.buffers[from.0].0,
                        &self.buffers[to.0].0,
                        offset,
                        chunk,
                    )?;
                }
                offset += chunk.len();
            }
        }
        self.uploaded += bytes;
        Ok(to)
    }

    /// # Safety
    /// SPIR-V must be trusted, require no optional device features (including
    /// integer dot), be valid for this device and use the five-storage-buffer ABI.
    pub unsafe fn kernel(&mut self, bytes: &[u8]) -> Result<Kernel> {
        let p = self.gpu().pipeline(bytes, c"main")?;
        let id = Kernel(self.kernels.len());
        self.kernels.push(p);
        Ok(id)
    }

    /// # Safety
    /// Dispatches must use this arena's kernels and slots. The caller must ensure
    /// buffer ranges, aliasing, all shader accesses and replay parameters are valid.
    pub unsafe fn record(&mut self, steps: &[Dispatch]) -> Result<Graph> {
        if steps.is_empty() || steps.len() > u32::MAX as usize / 5 {
            return Err("invalid Vulkan graph size".into());
        }
        let mut bindings = Vec::with_capacity(steps.len());
        for Dispatch(k, slots, count) in steps {
            if *count == 0 || *count > self.gpu().maximum_dispatch_groups_x() {
                return Err("invalid Vulkan workgroup count".into());
            }
            let pipeline = self.kernels.get(k.0).ok_or("invalid kernel")?;
            for s in slots {
                if self
                    .buffers
                    .get(s.0)
                    .is_none_or(|b| b.1 == Placement::Staging)
                {
                    return Err("invalid graph binding".into());
                }
            }
            bindings.push((pipeline, slots.map(|s| &self.buffers[s.0].0), count - 1));
        }
        let program = self.gpu().record(&bindings, true)?;
        let id = Graph(self.graphs.len());
        self.graphs.push(program);
        Ok(id)
    }

    fn mailbox(&self, slot: Slot, size: usize) -> Result<&Buffer> {
        let (b, kind) = self.buffers.get(slot.0).ok_or("invalid slot")?;
        if self.failed || *kind != Placement::Mailbox || size > b.size / 4 {
            return Err("invalid or unavailable Vulkan mailbox".into());
        }
        Ok(b)
    }

    pub fn write(&mut self, slot: Slot, words: &[u32]) -> Result<()> {
        let b = self.mailbox(slot, words.len())?;
        unsafe {
            self.gpu().write_words(b, words);
            self.gpu().flush(b)
        }
    }

    pub fn read(&self, slot: Slot, words: &mut [u32]) -> Result<()> {
        let b = self.mailbox(slot, words.len())?;
        unsafe {
            self.gpu().invalidate(b)?;
            std::ptr::copy_nonoverlapping(b.mapped.cast::<u32>(), words.as_mut_ptr(), words.len());
        }
        Ok(())
    }

    /// # Safety
    /// The graph and its current mailbox parameters must meet the contract of record.
    pub unsafe fn replay(&mut self, graph: Graph) -> Result<f64> {
        if self.failed {
            return Err("prior Vulkan submission failed".into());
        }
        let result = self
            .gpu()
            .submit(self.graphs.get(graph.0).ok_or("invalid graph")?);
        self.failed = result.is_err();
        result
    }
}

impl Drop for Arena {
    fn drop(&mut self) {
        let mut gpu = self.gpu.take().unwrap();
        unsafe {
            let _ = gpu.device.device_wait_idle();
            for graph in self.graphs.drain(..) {
                gpu.free_program(graph);
            }
            for kernel in self.kernels.drain(..) {
                gpu.free_pipeline(kernel);
            }
            for (buffer, _) in self.buffers.drain(..) {
                gpu.free(buffer);
            }
            let _ = gpu.finish();
        }
    }
}

fn repeated_fit(remaining: [u64; 3], recurring: [u64; 3]) -> usize {
    remaining
        .into_iter()
        .zip(recurring)
        .filter_map(|(free, cost)| free.checked_div(cost))
        .min()
        .unwrap_or(0) as usize
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn plane_upload_covers_each_destination_byte_once_including_a_short_last_batch() {
        for words in [4, 8] {
            let rows = 320;
            let blocks = 3;
            let stride = (words * 4 + 2) * blocks;
            let plan = PlaneUpload::new(rows, blocks, words, 131 * stride).unwrap();
            assert_eq!(plan.batch, 128);
            let mut coverage = vec![false; plan.bytes];
            let mut regions = Vec::new();
            for start in (0..rows).step_by(plan.batch) {
                let count = plan.batch.min(rows - start);
                plan.regions(start, count, &mut regions);
                let mut src = 0;
                for (index, region) in regions.iter().enumerate() {
                    let offset = region.dst_offset as usize;
                    let size = region.size as usize;
                    let first = index.min(blocks);
                    let width = if index < blocks { 2 } else { 4 };
                    assert_eq!(
                        offset,
                        rows * (first * 2 + (index - first) * 4) + start * width
                    );
                    assert_eq!(size, count * width);
                    assert_eq!(region.src_offset as usize, src);
                    assert_eq!((offset | size | src) % 4, 0);
                    src += size;
                    for mark in &mut coverage[offset..offset + size] {
                        assert!(!*mark);
                        *mark = true;
                    }
                }
                assert_eq!(src, count * stride);
            }
            assert!(coverage.iter().all(|x| *x));
        }
        assert!(PlaneUpload::new(65, 2, 4, 8192).is_err());
        assert!(PlaneUpload::new(64, 2, 4, 2303).is_err());
        assert!(PlaneUpload::new(64, usize::MAX, 4, 8192).is_err());
        assert!(PlaneUpload::new(64, 2, usize::MAX, 8192).is_err());
    }

    #[test]
    fn repeated_fit_respects_pools_and_allocation_count() {
        assert_eq!(repeated_fit([99, 0, 90], [10, 0, 8]), 9);
        assert_eq!(repeated_fit([99, 9, 90], [10, 10, 8]), 0);
        assert_eq!(repeated_fit([99, 20, 90], [10, 10, 8]), 2);
        assert_eq!(repeated_fit([99, 20, 15], [10, 10, 8]), 1);
    }
    #[test]
    fn no_implicit_spill_and_no_bar_as_system() {
        let mut p = vk::PhysicalDeviceMemoryProperties::default();
        p.memory_type_count = 3;
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let local = vk::MemoryPropertyFlags::DEVICE_LOCAL;
        p.memory_types[0].property_flags = host | local;
        p.memory_types[1].property_flags = host;
        p.memory_types[2].property_flags = local;
        assert_eq!(select_memory(&p, 7, Placement::Device), Some(2));
        assert_eq!(select_memory(&p, 7, Placement::System), Some(1));
        assert_eq!(select_memory(&p, 7, Placement::Staging), Some(1));
        assert_eq!(select_memory(&p, 1, Placement::Device), Some(0));
        assert_eq!(select_memory(&p, 1, Placement::System), None);
        assert_eq!(select_memory(&p, 2, Placement::Device), None);
        assert_eq!(select_memory(&p, 4, Placement::Mailbox), None);
    }
}
