// MMQ prefill can consume the immutable mapped expert catalog directly, without
// rebuilding a packed image for every tile. The catalog outlives all prompt work.
fn q4_prompt_lane_count(setting: Option<&str>) -> Result<usize, String> {
    match setting.map(str::trim) {
        Some("1") => Ok(1),
        Some("2") => Ok(2),
        None | Some("" | "0") => Ok(0),
        _ => Err("cuda_q4_prompt_lanes_invalid".into()),
    }
}

struct Q4PromptLane {
    ready: CudaSessionEvent,
    consumed: CudaSessionEvent,
    layer: Option<usize>,
    filled: usize,
    in_use: bool,
    used: bool,
}

#[derive(Default)]
struct Q4PromptStream {
    storage: Option<DeviceAllocation>,
    lanes: Vec<Q4PromptLane>,
    capacity: usize,
    stream: Option<u64>,
    copies: usize,
    uploaded_bytes: usize,
    tiles: usize,
    prefetched: usize,
    prior_tiles: usize,
    layer_tiles: usize,
}

impl Q4PromptStream {
    fn enqueue(
        &mut self,
        layer: usize,
        mapped: &MappedQ4ExpertLayer,
        transfer: &CudaSessionStream,
        budget: usize,
    ) -> Result<(), String> {
        let index = layer % self.lanes.len();
        let lane = &mut self.lanes[index];
        if lane.in_use {
            return Err("cuda_q4_prompt_overwrite_live_lane".into());
        }
        if lane.layer != Some(layer) {
            lane.filled = 0;
        }
        if lane.used && lane.filled == 0 {
            lane.consumed
                .wait(transfer, "q4_prompt_consumer_before_reuse")?;
        }
        let space = self
            .storage
            .as_ref()
            .ok_or("cuda_q4_prompt_storage_missing")?;
        let source = mapped.backing.as_slice();
        if source.len() != self.capacity {
            return Err("cuda_q4_prompt_size_changed".into());
        }
        let end = lane.filled.saturating_add(budget).min(source.len());
        if end <= lane.filled {
            return Ok(());
        }
        let source = &source[lane.filled..end];
        let dest = (space.pointer as usize + index * self.capacity + lane.filled) as *mut c_void;
        unsafe {
            copy_host_to_device_async(
                dest,
                source.as_ptr().cast(),
                source.len(),
                transfer.pointer(),
                "q4_prompt_layer_upload",
            )?;
        }
        if end == self.capacity {
            lane.ready.record(transfer, "q4_prompt_layer_ready")?;
        }
        lane.layer = Some(layer);
        lane.filled = end;
        self.copies += 1;
        self.uploaded_bytes += source.len();
        Ok(())
    }

    fn finish(&mut self, execution: &CudaSessionStream, cancelled: bool) -> Result<(), String> {
        self.prior_tiles = if cancelled { 0 } else { self.layer_tiles };
        self.layer_tiles = 0;
        for lane in &mut self.lanes {
            if lane.in_use {
                lane.consumed
                    .record(execution, "q4_prompt_layer_consumed")?;
                lane.used = true;
                lane.in_use = false;
            }
            if cancelled {
                lane.layer = None;
            }
        }
        Ok(())
    }
}

impl CudaPackedLinearBinding {
    pub fn retire_q4_prompt_stream(
        &self,
    ) -> Result<Option<(usize, usize, usize, usize, usize, usize)>, String> {
        if self.q4_prompt_lanes == 0 {
            return Ok(None);
        }
        let mut arena = self
            .moe_row_batch_arena
            .lock()
            .map_err(|_| "cuda_q4_prompt_arena_poisoned")?;
        let prompt = &mut arena.q4_prompt;
        let Some(storage) = prompt.storage.as_ref() else {
            return Ok(None);
        };
        let execution = self.borrow_execution_stream("q4_prompt_retire")?;
        if prompt.stream != Some(execution.address()) {
            return Err("cuda_q4_prompt_retire_stream_changed".into());
        }
        execution.synchronize("q4_prompt_reads_retired")?;
        self.expert_prefetch_stream()?
            .synchronize("q4_prompt_uploads_retired")?;
        let stats = (
            storage.bytes,
            prompt.lanes.len(),
            prompt.copies,
            prompt.prefetched,
            prompt.uploaded_bytes,
            prompt.tiles,
        );
        *prompt = Q4PromptStream::default();
        Ok(Some(stats))
    }

    // Blocking metadata transfers share a PCIe copy engine even on independent
    // CUDA streams. Start the read only after this tile's metadata is submitted.
    fn prefetch_q4_prompt_slice(
        &self,
        stream: &mut Q4PromptStream,
        (layer, layers, experts): (usize, usize, usize),
    ) -> Result<usize, String> {
        let next = layer + 1;
        if stream.lanes.len() < 2 || next >= layers || stream.prior_tiles == 0 {
            return Ok(0);
        }
        let lane = &stream.lanes[next % stream.lanes.len()];
        if lane.layer == Some(next) && lane.filled == stream.capacity {
            return Ok(0);
        }
        let registry = self
            .mapped_q4_experts
            .lock()
            .map_err(|_| "cuda_q4_prompt_registry_poisoned")?;
        let Some(mapped) = registry
            .get(&next)
            .filter(|m| m.keys.len() == experts && m.backing.len() == stream.capacity)
        else {
            return Ok(0);
        };
        let start = stream.uploaded_bytes;
        let budget = stream.capacity.div_ceil(stream.prior_tiles);
        stream.enqueue(next, mapped, self.expert_prefetch_stream()?, budget)?;
        if stream.lanes[next % stream.lanes.len()].filled == stream.capacity {
            stream.prefetched += 1;
        }
        Ok(stream.uploaded_bytes - start)
    }

    fn prepare_q4_prompt_stream(
        &self,
        stream: &mut Q4PromptStream,
        (layer, _, experts): (usize, usize, usize),
        selected: &[usize],
        requests: &[(CudaPackedLinearPlan, &[u8])],
    ) -> Result<Option<(Vec<PreparedHostWeight>, usize)>, String> {
        if selected.is_empty() || requests.len() != selected.len().saturating_mul(3) {
            return Ok(None);
        }
        let execution = self.borrow_execution_stream("q4_prompt_consumer")?;
        if stream.stream.is_some_and(|s| s != execution.address()) {
            return Ok(None);
        }
        if stream.storage.is_none() {
            // Leave retained expert tiers alone. For narrow prompts the normal
            // weight cache can avoid staging most of the catalog.
            if selected.len() < experts.div_ceil(2)
                || self
                    .mapped_q4_decode_hot
                    .lock()
                    .map_err(|_| "cuda_q4_prompt_hot_poisoned")?
                    .is_some()
            {
                return Ok(None);
            }
        }
        let registry = self
            .mapped_q4_experts
            .lock()
            .map_err(|_| "cuda_q4_prompt_registry_poisoned")?;
        let Some(mapped) = registry.get(&layer).filter(|m| m.keys.len() == experts) else {
            return Ok(None);
        };
        let bytes = mapped.backing.len();
        for (&id, triple) in selected.iter().zip(requests.chunks_exact(3)) {
            let Some(keys) = mapped.keys.get(id) else {
                return Ok(None);
            };
            for (key, (plan, payload)) in keys.iter().zip(triple) {
                if key.bytes != payload.len() || *key != Self::weight_cache_key(*plan, payload) {
                    return Ok(None);
                }
            }
        }
        if stream.storage.is_none() {
            let Some(memory) = self.mem_get_info else {
                return Ok(None);
            };
            let reserve = self
                .weight_cache
                .lock()
                .map_err(|_| "cuda_prefill_cache_poisoned")?
                .reserve_bytes;
            let (mut free, mut total) = (0, 0);
            if unsafe { memory(&mut free, &mut total) } != 0 {
                return Ok(None);
            }
            let lanes = self
                .q4_prompt_lanes
                .min(free.saturating_sub(reserve) / bytes);
            if lanes == 0 {
                return Ok(None);
            }
            let storage = allocate(bytes * lanes, "q4_prompt_stream")?;
            let mut slots = Vec::with_capacity(lanes);
            for _ in 0..lanes {
                slots.push(Q4PromptLane {
                    ready: CudaSessionEvent::create("q4_prompt_copy")?,
                    consumed: CudaSessionEvent::create("q4_prompt_consumer")?,
                    layer: None,
                    filled: 0,
                    in_use: false,
                    used: false,
                });
            }
            stream.lanes = slots;
            stream.capacity = bytes;
            stream.storage = Some(storage);
            stream.stream = Some(execution.address());
        }
        if stream.capacity != bytes {
            return Ok(None);
        }
        let index = layer % stream.lanes.len();
        let transfer = self.expert_prefetch_stream()?;
        let start = stream.uploaded_bytes;
        if stream.lanes[index].layer != Some(layer) || stream.lanes[index].filled != bytes {
            stream.enqueue(layer, mapped, transfer, bytes)?;
        }
        let first = !stream.lanes[index].in_use;
        if first {
            stream.lanes[index]
                .ready
                .wait(&execution, "q4_prompt_copy_before_consumers")?;
            stream.lanes[index].in_use = true;
            // Lookahead starts after the synchronous route metadata.
        }
        let base = stream
            .storage
            .as_ref()
            .ok_or("cuda_q4_prompt_storage_missing")?
            .pointer as usize
            + index * bytes;
        let mut prepared = Vec::with_capacity(requests.len());
        for &id in selected {
            for part in 0..3 {
                prepared.push(PreparedHostWeight {
                    pointer: (base + (3 * id + part) * mapped.stride) as *mut c_void,
                    cache_hit: !first,
                    bytes_uploaded: 0,
                    needs_staging: false,
                    stable_residency: false,
                    _transient: None,
                });
            }
        }
        stream.tiles += 1;
        stream.layer_tiles += 1;
        Ok(Some((prepared, stream.uploaded_bytes - start)))
    }
}

#[test]
fn q4_prompt_stream_disabled_unless_requested() {
    assert_eq!(q4_prompt_lane_count(None), Ok(0));
    assert_eq!(q4_prompt_lane_count(Some("0")), Ok(0));
    assert_eq!(q4_prompt_lane_count(Some("1")), Ok(1));
    assert_eq!(q4_prompt_lane_count(Some("2")), Ok(2));
    assert!(q4_prompt_lane_count(Some("3")).is_err());
}
