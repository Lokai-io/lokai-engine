use crate::device_selection::{select_vulkan_device_for, VulkanDeviceCandidate};
use ash::vk;
use serde_json::json;
use std::{ffi::CStr, time::Instant};
pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub unsafe fn load_platform_vulkan_entry() -> std::result::Result<ash::Entry, ash::LoadingError> {
    #[cfg(target_os = "android")]
    {
        ash::Entry::load_from("/system/lib64/libvulkan.so")
    }
    #[cfg(not(target_os = "android"))]
    {
        ash::Entry::load()
    }
}

#[cfg(feature = "resident-graph")]
pub mod resident;

pub struct Buffer {
    pub handle: vk::Buffer,
    memory: vk::DeviceMemory,
    mapped: *mut u8,
    size: usize,
    allocated: u64,
    pub memory_flags: u32,
    external: bool,
}

pub struct Pipeline {
    handle: vk::Pipeline,
    shader: vk::ShaderModule,
}

pub struct Program {
    cmd: vk::CommandBuffer,
    descriptors: vk::DescriptorPool,
    fence: vk::Fence,
}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    queue: vk::Queue,
    memory: vk::PhysicalDeviceMemoryProperties,
    limits: vk::PhysicalDeviceLimits,
    layout: vk::DescriptorSetLayout,
    pipe_layout: vk::PipelineLayout,
    commands: vk::CommandPool,
    external_host: Option<ash::ext::external_memory_host::Device>,
    pub inventory: serde_json::Value,
    owned_memory_bound: u64,
    live: u64,
    pub peak: u64,
    imported_live: u64,
    pub imported_peak: u64,
}

impl Gpu {
    pub fn maximum_dispatch_groups_x(&self) -> usize {
        self.limits.max_compute_work_group_count[0] as usize
    }
    pub unsafe fn new() -> Result<Self> {
        Self::new_with_owned_memory_bound(256 * 1024 * 1024)
    }

    /// Construct the physical owner with a capacity-planner-admitted bound.
    /// The default constructor preserves the original 256 MiB canary guard.
    pub unsafe fn new_with_owned_memory_bound(owned_memory_bound: u64) -> Result<Self> {
        Self::new_for_kernels(owned_memory_bound, true)
    }

    unsafe fn new_for_kernels(owned_memory_bound: u64, needs_dot: bool) -> Result<Self> {
        let requested = std::env::var("LOKAI_VULKAN_DEVICE_NAME").ok();
        Self::new_on_device(owned_memory_bound, needs_dot, requested.as_deref())
    }

    unsafe fn new_on_device(
        owned_memory_bound: u64,
        needs_dot: bool,
        requested_name: Option<&str>,
    ) -> Result<Self> {
        if owned_memory_bound == 0 {
            return Err("empty Vulkan owned-memory bound".into());
        }
        let entry = load_platform_vulkan_entry()?;
        let loader_api_version = entry
            .try_enumerate_instance_version()?
            .unwrap_or(vk::API_VERSION_1_0);
        let instance_api_version = loader_api_version.min(vk::API_VERSION_1_3);
        if instance_api_version < vk::API_VERSION_1_1 {
            return Err("Vulkan 1.1 or newer required".into());
        }
        let app = vk::ApplicationInfo::default().api_version(instance_api_version);
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let mut devices = Vec::new();
        for physical in instance.enumerate_physical_devices()? {
            let p = instance.get_physical_device_properties(physical);
            let name = CStr::from_ptr(p.device_name.as_ptr()).to_str()?.to_owned();
            let memory = instance.get_physical_device_memory_properties(physical);
            let compute_queue_family = instance
                .get_physical_device_queue_family_properties(physical)
                .iter()
                .position(|row| {
                    row.queue_count > 0 && row.queue_flags.contains(vk::QueueFlags::COMPUTE)
                })
                .map(|index| index as u32);
            let extension_names = instance
                .enumerate_device_extension_properties(physical)?
                .into_iter()
                .filter_map(|extension| {
                    CStr::from_ptr(extension.extension_name.as_ptr())
                        .to_str()
                        .ok()
                        .map(str::to_owned)
                })
                .collect::<Vec<_>>();
            let has_dot_extension = extension_names
                .iter()
                .any(|name| name == "VK_KHR_shader_integer_dot_product");
            let dot_is_core =
                instance_api_version >= vk::API_VERSION_1_3 && p.api_version >= vk::API_VERSION_1_3;
            let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut dot_properties = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
            if dot_is_core || has_dot_extension {
                instance.get_physical_device_features2(
                    physical,
                    &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut dot),
                );
                instance.get_physical_device_properties2(
                    physical,
                    &mut vk::PhysicalDeviceProperties2::default().push_next(&mut dot_properties),
                );
            }
            let candidate = VulkanDeviceCandidate {
                name,
                device_type: p.device_type.as_raw() as u32,
                vendor_id: p.vendor_id,
                api_version: p.api_version,
                compute_queue_family,
                shader_integer_dot_product: dot.shader_integer_dot_product == vk::TRUE,
                packed_signed_dot_accelerated: dot_properties
                    .integer_dot_product4x8_bit_packed_signed_accelerated
                    == vk::TRUE,
                max_compute_work_group_invocations: p.limits.max_compute_work_group_invocations,
                max_compute_work_group_size_x: p.limits.max_compute_work_group_size[0],
                external_memory_host: extension_names
                    .iter()
                    .any(|name| name == "VK_EXT_external_memory_host"),
            };
            let memory_heaps = (0..memory.memory_heap_count)
                .map(|index| {
                    let heap = memory.memory_heaps[index as usize];
                    json!({"bytes": heap.size, "flags": heap.flags.as_raw()})
                })
                .collect::<Vec<_>>();
            devices.push((
                physical,
                p,
                memory,
                candidate,
                memory_heaps,
                extension_names,
            ));
        }
        let candidates = devices
            .iter()
            .map(|(_, _, _, candidate, _, _)| candidate.clone())
            .collect::<Vec<_>>();
        let selected_index = match select_vulkan_device_for(&candidates, requested_name, needs_dot) {
            Ok(index) => index,
            Err(error) => {
                instance.destroy_instance(None);
                return Err(error.into());
            }
        };
        let (physical, p, memory, selected, _, selected_extensions) = &devices[selected_index];
        let physical = *physical;
        let p = *p;
        let mut dot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        dot.shader_integer_dot_product = vk::TRUE;
        let family = selected
            .compute_queue_family
            .ok_or("selected Vulkan device lost compute queue")?;
        let priorities = [1.0];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let dot_is_core =
            instance_api_version >= vk::API_VERSION_1_3 && p.api_version >= vk::API_VERSION_1_3;
        let has_dot_extension = selected_extensions
            .iter()
            .any(|name| name == "VK_KHR_shader_integer_dot_product");
        if needs_dot && !dot_is_core && !has_dot_extension {
            return Err("integer dot feature exposed without core or extension contract".into());
        }
        let mut extensions = Vec::new();
        if needs_dot && !dot_is_core && has_dot_extension {
            extensions.push(
                CStr::from_bytes_with_nul(b"VK_KHR_shader_integer_dot_product\0")
                    .expect("static Vulkan extension")
                    .as_ptr(),
            );
        }
        if selected.external_memory_host {
            extensions.push(ash::ext::external_memory_host::NAME.as_ptr());
        }
        let mut info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions);
        if needs_dot {
            info = info.push_next(&mut dot);
        }
        let device = instance.create_device(physical, &info, None)?;
        let queue = device.get_device_queue(family, 0);
        let external_host = selected
            .external_memory_host
            .then(|| ash::ext::external_memory_host::Device::new(&instance, &device));
        let inventory = devices
            .iter()
            .enumerate()
            .map(|(index, (_, properties, _, candidate, memory_heaps, extensions))| {
                json!({
                    "name": candidate.name,
                    "type": candidate.device_type,
                    "vendor": candidate.vendor_id,
                    "device_id": properties.device_id,
                    "api": candidate.api_version,
                    "driver": properties.driver_version,
                    "memory_heaps": memory_heaps,
                    "max_storage_buffer_range": properties.limits.max_storage_buffer_range,
                    "max_memory_allocation_count": properties.limits.max_memory_allocation_count,
                    "non_coherent_atom_size": properties.limits.non_coherent_atom_size,
                    "compute_queue_family": candidate.compute_queue_family,
                    "shader_integer_dot_product": candidate.shader_integer_dot_product,
                    "packed_signed_dot_accelerated": candidate.packed_signed_dot_accelerated,
                    "external_memory_host": candidate.external_memory_host,
                    "eligible": candidate.rejection_reasons_for(needs_dot).is_empty(),
                    "rejection_reasons": candidate.rejection_reasons_for(needs_dot),
                    "selected": index == selected_index,
                    "extensions": extensions,
                })
            })
            .collect::<Vec<_>>();
        let bindings: Vec<_> = (0..5)
            .map(|b| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        let layout = device.create_descriptor_set_layout(
            &vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings),
            None,
        )?;
        let layouts = [layout];
        let pipe_layout = device.create_pipeline_layout(
            &vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts),
            None,
        )?;
        let commands = device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family),
            None,
        )?;
        Ok(Self {
            _entry: entry,
            instance,
            device,
            queue,
            memory: *memory,
            limits: p.limits,
            layout,
            pipe_layout,
            commands,
            external_host,
            inventory: json!({
                "schema": "lokai.vulkan_device_inventory.v1",
                "selection_policy": "capability_ranked_fail_closed",
                "loader_api_version": loader_api_version,
                "instance_api_version": instance_api_version,
                "requires_integer_dot": needs_dot,
                "requested_exact_name": requested_name,
                "selected_name": selected.name,
                "devices": inventory,
            }),
            owned_memory_bound,
            live: 0,
            peak: 0,
            imported_live: 0,
            imported_peak: 0,
        })
    }

    unsafe fn allocate_internal(
        &mut self,
        logical_size: usize,
        prefer_cached_upload: bool,
    ) -> Result<Buffer> {
        let size = (logical_size + 3) & !3;
        if size == 0 || size > self.limits.max_storage_buffer_range as usize {
            return Err("storage range rejected".into());
        }
        let handle = self.device.create_buffer(
            &vk::BufferCreateInfo::default()
                .size(size as u64)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let req = self.device.get_buffer_memory_requirements(handle);
        if self
            .live
            .checked_add(self.imported_live)
            .and_then(|value| value.checked_add(req.size))
            .map_or(true, |value| value > self.owned_memory_bound)
        {
            return Err("admitted Vulkan owned-memory bound exceeded".into());
        }
        let visible = vk::MemoryPropertyFlags::HOST_VISIBLE;
        let coherent = visible | vk::MemoryPropertyFlags::HOST_COHERENT;
        let cached = visible | vk::MemoryPropertyFlags::HOST_CACHED;
        let find = |required: vk::MemoryPropertyFlags| {
            (0..self.memory.memory_type_count).find(|i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.memory.memory_types[*i as usize]
                        .property_flags
                        .contains(required)
            })
        };
        let ty = if prefer_cached_upload {
            find(cached).or_else(|| find(coherent))
        } else {
            find(coherent | vk::MemoryPropertyFlags::HOST_CACHED).or_else(|| find(coherent))
        }
        .or_else(|| {
            (0..self.memory.memory_type_count).find(|i| {
                req.memory_type_bits & (1 << i) != 0
                    && self.memory.memory_types[*i as usize]
                        .property_flags
                        .contains(visible)
            })
        })
        .ok_or("host-visible storage required")?;
        let memory_flags = self.memory.memory_types[ty as usize]
            .property_flags
            .as_raw();
        let memory = self.device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .allocation_size(req.size)
                .memory_type_index(ty),
            None,
        )?;
        self.device.bind_buffer_memory(handle, memory, 0)?;
        let mapped = self
            .device
            .map_memory(memory, 0, req.size, vk::MemoryMapFlags::empty())?
            .cast::<u8>();
        std::ptr::write_bytes(mapped, 0, size);
        self.live += req.size;
        self.peak = self.peak.max(self.live);
        Ok(Buffer {
            handle,
            memory,
            mapped,
            size,
            allocated: req.size,
            memory_flags,
            external: false,
        })
    }

    unsafe fn buffer_internal(
        &mut self,
        data: &[u8],
        prefer_cached_upload: bool,
    ) -> Result<Buffer> {
        let buffer = self.allocate_internal(data.len(), prefer_cached_upload)?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), buffer.mapped, data.len());
        self.flush(&buffer)?;
        Ok(buffer)
    }

    pub unsafe fn streaming_buffer(&mut self, size: usize) -> Result<Buffer> {
        self.allocate_internal(size, true)
    }

    pub unsafe fn host_pointer(&self, buffer: &Buffer) -> *mut u8 {
        buffer.mapped
    }

    pub unsafe fn external_host_buffer(
        &mut self,
        pointer: *mut u8,
        logical_size: usize,
    ) -> Result<Buffer> {
        const ALIGNMENT: usize = 4096;
        if pointer as usize % ALIGNMENT != 0 || logical_size == 0 {
            return Err("external host span alignment rejected".into());
        }
        let size = logical_size
            .checked_add(ALIGNMENT - 1)
            .ok_or("external host span overflow")?
            & !(ALIGNMENT - 1);
        if size > self.limits.max_storage_buffer_range as usize {
            return Err("external host storage range rejected".into());
        }
        let handle_type = vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT;
        let mut external_info =
            vk::ExternalMemoryBufferCreateInfo::default().handle_types(handle_type);
        let handle = self.device.create_buffer(
            &vk::BufferCreateInfo::default()
                .push_next(&mut external_info)
                .size(size as u64)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER)
                .sharing_mode(vk::SharingMode::EXCLUSIVE),
            None,
        )?;
        let requirements = self.device.get_buffer_memory_requirements(handle);
        if requirements.size > size as u64 {
            self.device.destroy_buffer(handle, None);
            return Err("external host allocation exceeds mapped span".into());
        }
        if self
            .live
            .checked_add(self.imported_live)
            .and_then(|value| value.checked_add(requirements.size))
            .map_or(true, |value| value > self.owned_memory_bound)
        {
            self.device.destroy_buffer(handle, None);
            return Err("admitted Vulkan owned-memory bound exceeded".into());
        }
        let external_host = self
            .external_host
            .as_ref()
            .ok_or("external host memory unsupported by selected Vulkan device")?;
        let mut host_properties = vk::MemoryHostPointerPropertiesEXT::default();
        let status = (external_host.fp().get_memory_host_pointer_properties_ext)(
            self.device.handle(),
            handle_type,
            pointer.cast(),
            &mut host_properties,
        );
        if status != vk::Result::SUCCESS {
            self.device.destroy_buffer(handle, None);
            return Err(format!("external host pointer rejected: {status:?}").into());
        }
        let eligible = requirements.memory_type_bits & host_properties.memory_type_bits;
        let coherent =
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let ty = (0..self.memory.memory_type_count)
            .find(|index| {
                eligible & (1 << index) != 0
                    && self.memory.memory_types[*index as usize]
                        .property_flags
                        .contains(coherent)
            })
            .or_else(|| {
                (0..self.memory.memory_type_count).find(|index| eligible & (1 << index) != 0)
            })
            .ok_or("external host pointer has no compatible memory type")?;
        let mut import = vk::ImportMemoryHostPointerInfoEXT::default()
            .handle_type(handle_type)
            .host_pointer(pointer.cast());
        let memory = self.device.allocate_memory(
            &vk::MemoryAllocateInfo::default()
                .push_next(&mut import)
                .allocation_size(requirements.size)
                .memory_type_index(ty),
            None,
        )?;
        self.device.bind_buffer_memory(handle, memory, 0)?;
        self.imported_live = self.imported_live.saturating_add(requirements.size);
        self.imported_peak = self.imported_peak.max(self.imported_live);
        Ok(Buffer {
            handle,
            memory,
            mapped: pointer,
            size: logical_size,
            allocated: requirements.size,
            memory_flags: self.memory.memory_types[ty as usize]
                .property_flags
                .as_raw(),
            external: true,
        })
    }

    pub unsafe fn buffer(&mut self, data: &[u8]) -> Result<Buffer> {
        self.buffer_internal(data, false)
    }

    pub unsafe fn cached_upload_buffer(&mut self, data: &[u8]) -> Result<Buffer> {
        self.buffer_internal(data, true)
    }

    pub unsafe fn floats(&mut self, data: &[f32]) -> Result<Buffer> {
        self.buffer(std::slice::from_raw_parts(
            data.as_ptr().cast(),
            data.len() * 4,
        ))
    }

    pub unsafe fn params(&mut self, cols: usize, rows: usize, mode: u32) -> Result<Buffer> {
        let words = [cols as u32, rows as u32, mode, 0];
        self.buffer(std::slice::from_raw_parts(words.as_ptr().cast(), 16))
    }

    pub unsafe fn read(&self, b: &Buffer) -> Vec<f32> {
        std::slice::from_raw_parts(b.mapped.cast::<f32>(), b.size / 4).to_vec()
    }

    pub unsafe fn mapped_bytes<'a>(&self, b: &'a Buffer) -> &'a [u8] {
        std::slice::from_raw_parts(b.mapped, b.size)
    }

    pub unsafe fn clear(&self, b: &Buffer) -> Result<()> {
        std::ptr::write_bytes(b.mapped, 0, b.size);
        self.flush(b)
    }

    pub unsafe fn reset(&self, b: &Buffer, values: &[f32]) {
        assert!(values.len() * 4 <= b.size);
        std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), b.mapped, values.len() * 4);
    }

    pub unsafe fn write_bytes(&self, b: &Buffer, values: &[u8]) {
        assert!(values.len() <= b.size);
        std::ptr::copy_nonoverlapping(values.as_ptr(), b.mapped, values.len());
    }

    pub unsafe fn write_bytes_at(&self, b: &Buffer, offset: usize, values: &[u8]) {
        assert!(offset
            .checked_add(values.len())
            .is_some_and(|end| end <= b.size));
        std::ptr::copy_nonoverlapping(values.as_ptr(), b.mapped.add(offset), values.len());
    }

    pub unsafe fn flush(&self, b: &Buffer) -> Result<()> {
        let flags = vk::MemoryPropertyFlags::from_raw(b.memory_flags);
        if !flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) {
            self.device
                .flush_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(b.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)])?;
        }
        Ok(())
    }

    pub unsafe fn invalidate(&self, b: &Buffer) -> Result<()> {
        let flags = vk::MemoryPropertyFlags::from_raw(b.memory_flags);
        if !flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT) {
            self.device
                .invalidate_mapped_memory_ranges(&[vk::MappedMemoryRange::default()
                    .memory(b.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE)])?;
        }
        Ok(())
    }

    pub unsafe fn read_f32_range(&self, b: &Buffer, offset: usize, len: usize) -> Vec<f32> {
        assert!((offset + len) * 4 <= b.size);
        std::slice::from_raw_parts(b.mapped.cast::<f32>().add(offset), len).to_vec()
    }

    pub unsafe fn write_words(&self, b: &Buffer, values: &[u32]) {
        assert!(values.len() * 4 <= b.size);
        std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), b.mapped, values.len() * 4);
    }

    pub unsafe fn free(&mut self, b: Buffer) {
        if !b.external && !b.mapped.is_null() {
            self.device.unmap_memory(b.memory);
        }
        self.device.destroy_buffer(b.handle, None);
        self.device.free_memory(b.memory, None);
        if b.external {
            self.imported_live -= b.allocated;
        } else {
            self.live -= b.allocated;
        }
    }

    pub unsafe fn pipeline(&self, bytes: &[u8], entry: &CStr) -> Result<Pipeline> {
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        let shader = self
            .device
            .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader)
            .name(entry);
        let handle = self
            .device
            .create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .stage(stage)
                    .layout(self.pipe_layout)],
                None,
            )
            .map_err(|(_, e)| e)?[0];
        Ok(Pipeline { handle, shader })
    }

    pub unsafe fn program(&self, steps: &[(&Pipeline, [&Buffer; 5], usize)]) -> Result<Program> {
        self.record(steps, false)
    }

    unsafe fn record(
        &self,
        steps: &[(&Pipeline, [&Buffer; 5], usize)],
        replay: bool,
    ) -> Result<Program> {
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(5 * steps.len() as u32)];
        let descriptors = self.device.create_descriptor_pool(
            &vk::DescriptorPoolCreateInfo::default()
                .max_sets(steps.len() as u32)
                .pool_sizes(&sizes),
            None,
        )?;
        let layouts = vec![self.layout; steps.len()];
        let sets = self.device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptors)
                .set_layouts(&layouts),
        )?;
        let cmd = self.device.allocate_command_buffers(
            &vk::CommandBufferAllocateInfo::default()
                .command_pool(self.commands)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1),
        )?[0];
        self.device
            .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        // Host writes precede queue submission; every later dependency remains on GPU.
        for (i, (pipeline, buffers, rows)) in steps.iter().enumerate() {
            if *rows + 1 > self.limits.max_compute_work_group_count[0] as usize {
                return Err("dispatch range rejected".into());
            }
            let infos: Vec<_> = buffers
                .iter()
                .map(|b| {
                    [vk::DescriptorBufferInfo::default()
                        .buffer(b.handle)
                        .range(b.size as u64)]
                })
                .collect();
            let writes: Vec<_> = infos
                .iter()
                .enumerate()
                .map(|(j, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(sets[i])
                        .dst_binding(j as u32)
                        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                        .buffer_info(info)
                })
                .collect();
            self.device.update_descriptor_sets(&writes, &[]);
            self.device
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, pipeline.handle);
            self.device.cmd_bind_descriptor_sets(
                cmd,
                vk::PipelineBindPoint::COMPUTE,
                self.pipe_layout,
                0,
                &[sets[i]],
                &[],
            );
            self.device.cmd_dispatch(cmd, (*rows + 1) as u32, 1, 1);
            let island_boundary = i + 1 == steps.len();
            let dst_access = if island_boundary && !replay {
                vk::AccessFlags::HOST_READ
            } else if island_boundary {
                vk::AccessFlags::HOST_READ
                    | vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
            } else {
                vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE
            };
            let dst_stage = if island_boundary && !replay {
                vk::PipelineStageFlags::HOST
            } else if island_boundary {
                vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER
            } else {
                vk::PipelineStageFlags::COMPUTE_SHADER
            };
            let barrier = [vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(dst_access)];
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                dst_stage,
                vk::DependencyFlags::empty(),
                &barrier,
                &[],
                &[],
            );
        }
        self.device.end_command_buffer(cmd)?;
        let fence = self
            .device
            .create_fence(&vk::FenceCreateInfo::default(), None)?;
        Ok(Program {
            cmd,
            descriptors,
            fence,
        })
    }

    pub unsafe fn submit(&self, p: &Program) -> Result<f64> {
        let started = Instant::now();
        self.submit_async(p)?;
        self.wait(p)?;
        Ok(started.elapsed().as_secs_f64() * 1000.)
    }

    pub unsafe fn submit_async(&self, p: &Program) -> Result<f64> {
        self.device.reset_fences(&[p.fence])?;
        let commands = [p.cmd];
        let start = Instant::now();
        self.device.queue_submit(
            self.queue,
            &[vk::SubmitInfo::default().command_buffers(&commands)],
            p.fence,
        )?;
        Ok(start.elapsed().as_secs_f64() * 1000.)
    }

    pub unsafe fn wait(&self, p: &Program) -> Result<f64> {
        let start = Instant::now();
        self.device
            .wait_for_fences(&[p.fence], true, 20_000_000_000)?;
        Ok(start.elapsed().as_secs_f64() * 1000.)
    }

    pub unsafe fn free_program(&self, p: Program) {
        self.device.destroy_fence(p.fence, None);
        self.device.free_command_buffers(self.commands, &[p.cmd]);
        self.device.destroy_descriptor_pool(p.descriptors, None);
    }

    pub unsafe fn free_pipeline(&self, p: Pipeline) {
        self.device.destroy_pipeline(p.handle, None);
        self.device.destroy_shader_module(p.shader, None);
    }

    pub unsafe fn finish(self) -> Result<()> {
        if self.live != 0 {
            return Err("canary buffer lifetime leak".into());
        }
        self.device.device_wait_idle()?;
        self.device.destroy_command_pool(self.commands, None);
        self.device.destroy_pipeline_layout(self.pipe_layout, None);
        self.device.destroy_descriptor_set_layout(self.layout, None);
        self.device.destroy_device(None);
        self.instance.destroy_instance(None);
        Ok(())
    }
}
