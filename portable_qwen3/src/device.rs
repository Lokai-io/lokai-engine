use super::Result;
use ash::vk;
use lokai_backend_vulkan::pixel_compute::load_platform_vulkan_entry;
use lokai_model_qwen3_vulkan::{History, Plan};
use std::ffi::CStr;

const MIB: u64 = 1 << 20;

#[derive(Debug, Clone)]
pub struct Card {
    pub name: String,
    pub budget: u64,
    pub shared: bool,
}

impl Card {
    fn measured(&self) -> Option<u32> {
        match self.name.as_str() {
            "AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)" => Some(35),
            "NVIDIA GeForce GTX 960" => Some(24),
            _ => None,
        }
    }
}

// Take one snapshot before loading weights. Never add different heaps on
// the same adapter: some drivers expose the same memory through two views.
pub fn inventory() -> Result<Vec<Card>> {
    let mut cards = vec![];
    // SAFETY: all Vulkan handles and borrowed properties are local to this
    // snapshot. No device or queue outlives the instance or loader.
    unsafe {
        let entry = load_platform_vulkan_entry()?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let instance = entry.create_instance(
            &vk::InstanceCreateInfo::default().application_info(&app),
            None,
        )?;
        let devices = instance.enumerate_physical_devices();
        for &device in devices.iter().flatten() {
            let p = instance.get_physical_device_properties(device);
            let shared = p.device_type == vk::PhysicalDeviceType::INTEGRATED_GPU;
            if !shared && p.device_type != vk::PhysicalDeviceType::DISCRETE_GPU {
                continue;
            }
            let name = CStr::from_ptr(p.device_name.as_ptr())
                .to_string_lossy()
                .into_owned();
            let extensions = instance
                .enumerate_device_extension_properties(device)
                .unwrap_or_default();
            let has_budget = extensions.iter().any(|e| {
                CStr::from_ptr(e.extension_name.as_ptr()) == ash::ext::memory_budget::NAME
            });
            let mut report = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
            let mut props = vk::PhysicalDeviceMemoryProperties2::default();
            if has_budget {
                props = props.push_next(&mut report);
            }
            instance.get_physical_device_memory_properties2(device, &mut props);
            let memory = props.memory_properties;
            let budget = memory.memory_heaps[..memory.memory_heap_count as usize]
                .iter()
                .enumerate()
                .filter(|(_, heap)| heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
                .map(|(i, heap)| {
                    let free = if has_budget {
                        report.heap_budget[i]
                            .saturating_sub(report.heap_usage[i])
                            .min(heap.size)
                    } else {
                        heap.size / 4 * 3
                    };
                    free.saturating_sub((free / 32).clamp(96 * MIB, 512 * MIB))
                })
                .max()
                .unwrap_or(0);
            if !name.is_empty() && !name.chars().any(char::is_control) {
                cards.push(Card {
                    name,
                    shared,
                    budget,
                });
            }
        }
        instance.destroy_instance(None);
        devices?;
    }
    Ok(cards)
}

#[derive(Debug)]
pub struct Route<'a> {
    pub first: &'a Card,
    pub second: Option<&'a Card>,
    pub plan: Plan,
}

pub fn routes<'a>(cards: &'a [Card], q4: bool, rows: usize, requested: &str) -> Vec<Route<'a>> {
    let mut options = vec![];
    let mut ranked: Vec<_> = cards
        .iter()
        .filter(|c| {
            (!c.shared || requested == c.name || requested == "vulkan")
                && cards.iter().filter(|other| c.name == other.name).count() == 1
        })
        .collect();
    // Never assume a measured older card beats an unknown larger device.
    let measured_pair = ranked.iter().all(|c| c.measured().is_some());
    ranked.sort_by_key(|c| {
        std::cmp::Reverse((!c.shared, measured_pair.then(|| c.measured()), c.budget))
    });
    let history = History::PagedF16;
    let weights = (if q4 { 2160 } else { 4076 }) * MIB;
    for (first, second) in ranked.iter().map(|&a| (a, None)).chain(
        ranked
            .iter()
            .enumerate()
            .flat_map(|(i, &a)| ranked[i + 1..].iter().map(move |&b| (a, Some(b)))),
    ) {
        if !matches!(requested, "auto" | "vulkan") && (first.name != requested || second.is_some())
        {
            continue;
        }
        // Split only for capacity, never on two aliases of unified memory.
        let total = match second {
            Some(b) if !first.shared && !b.shared => first
                .budget
                .saturating_add(b.budget)
                .saturating_sub(if q4 { 210 * MIB } else { 395 * MIB }),
            Some(_) => continue,
            None => first.budget,
        };
        // Leave room for graph storage and whole-layer rounding on a split.
        // The engine still checks actual device allocation sizes at open.
        let available = total.saturating_sub(weights);
        let capacity = if rows == 0 {
            let reserve = if second.is_some() { 256 } else { 64 };
            let pages = available.saturating_sub(reserve * MIB) / 4 * 3
                / (128 * history.bytes_per_row() as u64);
            (pages as usize * 128).min(262144)
        } else {
            rows
        };
        if capacity < 2
            || available < capacity.next_multiple_of(128) as u64 * history.bytes_per_row() as u64
        {
            continue;
        }
        let tahiti = first.name == "AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)";
        options.push(Route {
            first,
            second,
            plan: Plan {
                local_bytes: first.budget,
                system_bytes: 64 * MIB,
                capacity,
                device_layers: None,
                system_weight_layers: 0,
                // Keep shared-memory submissions short on small integrated GPUs.
                tile: if first.shared { 4 } else { 16 },
                splits: if tahiti && q4 { 8 } else { 4 },
                single_row_splits: Some(if tahiti { 8 } else { 4 }),
                tail_tile: (!first.shared).then_some(4),
                history,
            },
        });
    }
    options
}

#[cfg(test)]
mod tests {
    use super::*;
    fn card(name: &str, mib: u64) -> Card {
        Card {
            name: name.into(),
            shared: false,
            budget: mib * MIB,
        }
    }
    #[test]
    fn prefer_measured_single_then_split_then_cpu() {
        let cards = [
            card("NVIDIA GeForce GTX 960", 3650),
            card("AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)", 2720),
        ];
        let small = routes(&cards, true, 1280, "auto");
        assert_eq!(small[0].plan.capacity, 1280);
        let auto = routes(&cards, true, 0, "auto");
        assert!(auto[0].plan.capacity > 1280 && auto[0].plan.capacity < auto[1].plan.capacity);
        assert_eq!(small[0].first.name, cards[1].name);
        assert!(small[0].second.is_none());
        let large = routes(&cards, false, 3584, "auto");
        assert_eq!(large.len(), 1);
        assert_eq!(large[0].second.unwrap().name, cards[0].name);
        assert!(routes(&cards, false, 262144, "auto").is_empty());
        assert!(routes(&cards, true, 1280, "not present").is_empty());
        assert_eq!(routes(&cards, true, 1280, &cards[0].name).len(), 1);
    }
    #[test]
    fn no_duplicate_device_names_or_implicit_uma() {
        let mut gpu = card("shared", 8192);
        gpu.shared = true;
        assert!(routes(&[gpu.clone()], true, 1280, "auto").is_empty());
        let integrated = [gpu.clone()];
        let plans = routes(&integrated, true, 1280, "vulkan");
        assert_eq!(plans.len(), 1);
        assert_eq!(plans[0].plan.tile, 4);
        assert_eq!(plans[0].plan.tail_tile, None);
        assert!(routes(&[gpu.clone(), gpu], true, 1280, "vulkan").is_empty());
    }
}
