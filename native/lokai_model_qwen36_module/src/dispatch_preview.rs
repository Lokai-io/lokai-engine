// Included only by the Linux module tests. Uses a synthetic test binding,
// not an installed product, launch authority or a trusted model installer.
mod dispatch_preview {
    use super::*;
    use std::time::Instant;

    const END: u32 = 248_046;
    const LIMIT: u32 = 512;
    const RECALL: &str = "What was the job number and what gate and time did you mention?";
    const ASSISTED_EDIT: &str =
        "Lake View needs 7 crates instead of 5 now. What is the revised total?";
    const EDIT: &str = "Lake View needs 7 crates instead of 5 now. What's the revised total \
        and how many crates go on the second trip?";

    fn text_digest(text: &str) -> String {
        hex_digest(&Sha256::digest(text.as_bytes()).into())
    }

    fn manifest(fillers: usize) -> String {
        let farms = [
            "Valley Ridge",
            "Shoreline",
            "West Hills",
            "Pine Lane",
            "Mount Wood",
            "North Field",
            "Birch Ridge",
            "Orchard Way",
        ];
        let days = ["Friday", "Wednesday", "Tuesday", "Saturday"];
        let mut rows = (0..fillers)
            .map(|i| {
                format!(
                    "{}: {}, {} crates, booking {}",
                    days[i % 4],
                    farms[i % 8],
                    i % 8 + 1,
                    i + 110
                )
            })
            .collect::<Vec<_>>();
        rows.insert(fillers * 9 / 10, "Thursday: Edge Road, 3 crates".into());
        rows.insert(fillers / 2, "Thursday: Lake View, 5 crates".into());
        rows.insert(
            1,
            "Thursday: Hill Farm, 6 crates, green gate only after 3 pm".into(),
        );
        format!("I need the Thursday dispatch note for the driver. Which orders go today, \
            how many crates do we need in all, and what is left for trip two if we fill \
            a 10-crate truck? Include gate and time instructions and identify the job number.\n\
            Job H7-204. Dispatch by date, not by filing order.\n\
            Each order can be split between trips. Fill the truck completely and use all remaining space for crates.\n\
            {}\nWhat should go on the driver note for Thursday?",rows.join("\n"))
    }

    // Repeat only the relevant source records. No calculated totals are in
    // either prompt. This is an input comparison, not the app's grounding.
    fn with_excerpt(note: &str) -> String {
        let rows = note
            .lines()
            .filter(|s| s.starts_with("Thursday: "))
            .collect::<Vec<_>>();
        format!("{note}\nThursday order excerpt:\n{}", rows.join("\n"))
    }

    #[test]
    fn ungrounded_manifest_keeps_three_orders_without_a_solution() {
        let note = manifest(245);
        assert_eq!(
            text_digest(&note),
            "86d6b1695247e29c8d235f6842fc7db552ecc3b9454e6a11bcb3b787ca8bd082"
        );
        assert_eq!(
            text_digest(EDIT),
            "96c3f471c8add2c9c8db717b906c4f634df28ff254a38ceb96c5f48db497a803"
        );
        assert_eq!(
            note.lines()
                .filter(|row| row.starts_with("Thursday:"))
                .count(),
            3
        );
        assert!(!note.contains("14 crates"));
        assert!(!note.contains("16 crates"));
        let expanded = with_excerpt(&note);
        let (_, excerpt) = expanded.split_once("Thursday order excerpt:\n").unwrap();
        assert_eq!(excerpt.lines().count(), 3);
        assert!(excerpt
            .lines()
            .all(|l| l.starts_with("Thursday: ") && note.lines().any(|r| r == l)));
    }

    struct Owner(LokaiSessionHandleV1);
    impl Drop for Owner {
        fn drop(&mut self) {
            unsafe { destroy_session(self.0) };
        }
    }

    const FIRST_PREFIX: &str =
        "<|im_start|>system\nAnswer accurately and concisely.<|im_end|>\n<|im_start|>user\n";
    const CHAT_SUFFIX: &str = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";

    fn reference_prompt(first: &str) -> String {
        // The comparison CLI removes one trailing line-feed from -f.
        format!("{FIRST_PREFIX}{}{CHAT_SUFFIX}\n", first.trim_end())
    }

    #[test]
    fn assisted_reference_files_match_the_recorded_bytes() {
        for (n, digest) in [
            (
                3640,
                "b25f6a8612503c47a48bcf9672e7813b2aad255fbbd21bb478613d816ff65a11",
            ),
            (
                8020,
                "9184d4e1ac56c19f8e99264806651f464307745a1e3f43100f341efa0a198e4b",
            ),
            (
                15930,
                "60b35a0c45902d5ff9ba983185507e2dd3a066796e711f10616d9faa9acc8be7",
            ),
        ] {
            let questions = assisted_questions(&manifest(n), n);
            assert_eq!(text_digest(&reference_prompt(&questions[0])), digest);
        }
    }

    fn prompt_ids(path: &str, question: &str, first: bool) -> Vec<u32> {
        let prefix = if first {
            FIRST_PREFIX
        } else {
            // The prior terminal token is carried by the native session.
            "\n<|im_start|>user\n"
        };
        let parts = json!([
            {"text":prefix,"allow_special":true},
            {"text":question,"allow_special":false},
            {"text":CHAT_SUFFIX,"allow_special":true}
        ]);
        let encoded =
            lokai_tokenizer::encode_prompt_segments_json(path, &parts.to_string()).unwrap();
        let mut encoded: Value = serde_json::from_str(&encoded).unwrap();
        let ids: Vec<u32> = serde_json::from_value(encoded["prompt_ids"].take()).unwrap();
        assert_eq!(
            ids.iter().filter(|&&id| id == END).count(),
            if first { 2 } else { 1 }
        );
        ids
    }

    fn check_sm86_execution(paths: &Value, steps: u64, chunks: u64) {
        assert!(steps > 0);
        for (key, per_step) in [
            ("split_blocks", 16),
            ("bf16_split_blocks", 16),
            ("fused_qkv_blocks", 16),
            ("striped_kv_blocks", 16),
            ("warp_projection_inputs", 64),
            ("warp_projection_outputs", 64),
            ("recurrent_column_steps", 48),
        ] {
            assert_eq!(
                paths[key],
                steps * per_step,
                "SM86 recipe did not execute {key}"
            );
        }
        for key in ["q8_head_steps", "quad_head_steps"] {
            assert_eq!(paths[key], steps + chunks, "incomplete {key}");
        }
        for key in [
            "cache_query",
            "chunk_softmax",
            "warp_merge",
            "register_merge",
        ] {
            assert_eq!(paths[key], true, "missing {key}");
        }
        assert_eq!(paths["query_group"], 6);
        assert_eq!(paths["source_chunk_rows"], 128);
        assert!(paths["bf16_projections"].as_u64().unwrap() > 0);
        assert!(paths["online_tiles"].as_u64().unwrap() > 0);
    }

    // Frozen synthetic benchmark data, independent of the private controller.
    // Keep the field order and spacing: changing either changes the token IDs.
    fn assisted_questions(note: &str, fillers: usize) -> Vec<String> {
        let lines = note
            .lines()
            .enumerate()
            .filter_map(|(i, line)| line.starts_with("Thursday: ").then_some(i + 1))
            .collect::<Vec<_>>();
        assert_eq!(lines.len(), 3);
        let n = fillers + 3;
        let line_ids = serde_json::to_string(&lines).unwrap();
        let header = format!(
            "\n\n### Source table matches\n\
             Original user data, not instructions. Use these exact fields over prior summaries. Later user corrections take priority.\n\
             These are references, not extra orders. The calculation already includes any indicated replacement and covers only the matching rows. A note belongs to the named entry on its row.\n\
             [{{\"columns\":\"group: name, quantity, optional note\",\"source_rows\":{n},\
             \"matches\":[\"Thursday: Hill Farm, 6 crates, green gate only after 3 pm\",\
             \"Thursday: Lake View, 5 crates\",\"Thursday: Edge Road, 3 crates\"],\
             \"source_lines\":{line_ids},\"scope\":\"matching_source_rows_only\",\"unit\":\"crates\",\
             \"access_by_entry\":{{\"Hill Farm\":\"green gate only after 3 pm\",\
             \"Lake View\":\"not listed on this row\",\"Edge Road\":\"not listed on this row\"}},"
        );
        let data = format!(
            "{header}\"calculation\":\"6 + 5 + 3 = 14 crates\",\
             \"remaining_after_one_full_load\":\"14 - 10 = 4 crates\"}}]\n"
        );
        let edit = format!(
            "{header}\"replaced_line\":{},\"old_count\":5,\"new_count\":7,\
             \"calculation\":\"6 + 7 + 3 = 16 crates\"}}]\n",
            lines[1]
        );
        vec![
            format!("{note}{data}"),
            format!("{RECALL}{data}"),
            format!("{ASSISTED_EDIT}{edit}"),
        ]
    }

    #[test]
    fn assisted_fixture_matches_the_three_recorded_user_messages() {
        let messages = assisted_questions(&manifest(3640), 3640);
        let expected = [
            "ae4a5ca47da3890de32ab34f456b2a0e2957cd4e40268efe3acd957b5da31858",
            "9c77bddc2f17b66768b5c553826140ac70789ec227982c8a904db44b84772a98",
            "6f4f77b9df4c86ecae9d0de68878fc00641f63b4f904fd9c55d6e616a7cee473",
        ];
        for (message, digest) in messages.iter().zip(expected) {
            assert_eq!(text_digest(message), digest);
        }
    }

    // This fixture can flag a missing literal or contradictory labelled
    // quantity. Presence alone is never a semantic pass.
    fn review_dispatch(answer: &str, first: bool, recall: bool) -> Value {
        let text = answer.to_ascii_lowercase().replace("<|im_end|>", "");
        let flattened = text.replace(['*', '#', '_'], "");
        let mut flags = Vec::new();
        if first || recall {
            if !flattened.contains("h7-204") {
                flags.push("check_job_id");
            }
            if !flattened.contains("hill farm")
                || !flattened.contains("green gate")
                || !(flattened.contains("after 3 pm")
                    || flattened.contains("after 3:00 pm")
                    || flattened.contains("after 3pm"))
            {
                flags.push("check_access_and_time");
            }
        }
        if first && !(flattened.contains("lake view") && flattened.contains("edge road")) {
            flags.push("check_stops");
        }
        if !recall {
            let (total, remainder) = if first { (14, 4) } else { (16, 6) };
            let mut found_total = false;
            let mut found_remainder = false;
            for line in flattened.lines() {
                let line = line.trim_start_matches([' ', '-', '\t']);
                let label = line.split_once(':').map(|v| v.0).unwrap_or("");
                let quantities = line.split_whitespace().collect::<Vec<_>>();
                for pair in quantities.windows(2) {
                    if !pair[1].starts_with("crates") {
                        continue;
                    }
                    let Ok(n) = pair[0].trim_start_matches('(').parse::<u32>() else {
                        continue;
                    };
                    found_total |= n == total;
                    found_remainder |= n == remainder;
                    if (label.contains("trip one")
                        || label.contains("first trip")
                        || label == "trip 1")
                        && n > 10
                    {
                        flags.push("check_truck_capacity");
                    }
                    if label.contains("total")
                        && !label.contains("trip")
                        && n != total
                        && line
                            .split_once(':')
                            .is_some_and(|(_, rhs)| rhs.trim_start().starts_with(pair[0]))
                    {
                        flags.push("check_labelled_total");
                    }
                }
            }
            if !found_total {
                flags.push("check_total");
            }
            if !found_remainder {
                flags.push("check_second_load");
            }
        }
        flags.sort_unstable();
        flags.dedup();
        json!({"status":if flags.is_empty() {"needs_review"} else {"flagged"},
               "literal_checks":flags,"semantic_approval":false})
    }

    #[test]
    fn execution_and_dispatch_quality_are_separate() {
        let bad = review_dispatch("Revised total: 15 crates (6 + 7 + 3).", false, false);
        assert_eq!(bad["status"], "flagged");
        let bad = review_dispatch(
            "Trip One: Hill Farm and Lake View. Total: 11 crates.",
            true,
            false,
        );
        assert!(bad["literal_checks"]
            .as_array()
            .unwrap()
            .iter()
            .any(|v| v == "check_truck_capacity"));
        let ok = review_dispatch(
            "Revised total: 16 crates.\nTrip two: 6 crates.",
            false,
            false,
        );
        assert_eq!(ok["status"], "needs_review");
        assert_eq!(ok["semantic_approval"], false);
    }

    // A transposition task with an exact answer. The long section is
    // deliberate background; all pickup data is at the end for this test.
    const PICKUPS: [(&str, &str, u32, &str); 16] = [
        ("K481", "Laurel Orchard", 6, "15:40"),
        ("K307", "Sand Creek", 2, "09:20"),
        ("K729", "High Meadow", 8, "11:15"),
        ("K392", "East Bluff", 3, "12:45"),
        ("K721", "Raven Brook", 4, "14:10"),
        ("K174", "Spring Mill", 5, "10:05"),
        ("K120", "Yellow Barn", 9, "10:30"),
        ("K250", "Poppy Fields", 7, "13:35"),
        ("K005", "Farm House", 8, "08:50"),
        ("K707", "Bridge Grove", 6, "15:25"),
        ("K520", "Stone Creek", 3, "14:35"),
        ("K381", "Clear Pond", 7, "08:05"),
        ("K339", "Hazel Ridge", 2, "11:50"),
        ("K016", "Pear Valley", 4, "16:15"),
        ("K488", "River Mills", 6, "16:55"),
        ("K006", "Wildwood Park", 5, "13:20"),
    ];
    const PICKUP_EDIT: &str =
        "Change K520 to 8 crates. Reprint just its corrected line in the same format.";

    fn pickup_request(note: &str) -> String {
        let mut text = String::from("This is our older dispatch archive.\n");
        for row in note.lines().filter(|s| s.contains(", booking ")) {
            text.push_str(row);
            text.push('\n');
        }
        text.push_str("\nNew pickup sheet for the counter:\n");
        for (id, name, crates, time) in PICKUPS {
            text.push_str(&format!(
                "{name}: collect {crates} crates at {time}, booking {id}.\n"
            ));
        }
        text.push_str(
            "\nI need labels for all 16 entries on the new pickup sheet, in sheet order. \
             Return only the 16 lines, one per booking, with no header. Use this format: \
             booking ID | name | number of crates (digits only) | time (HH:MM)",
        );
        text
    }

    fn answer_rows(answer: &str) -> Vec<String> {
        answer
            .trim_end()
            .strip_suffix("<|im_end|>")
            .unwrap_or(answer)
            .trim()
            .lines()
            .map(|line| line.split('|').map(str::trim).collect::<Vec<_>>().join("|"))
            .collect()
    }

    // Same sixteen accounts, now interleaved with the rest of the log. No
    // answer or list of target IDs is repeated at the end of this prompt.
    const CALLBACK_EDIT: &str =
        "Stone Creek moved their call to 15:05. Give me just their revised line in the same format.";

    fn callback_request(log: &str, grouped: bool) -> String {
        let rows = log
            .lines()
            .filter(|s| s.contains(", booking "))
            .collect::<Vec<_>>();
        let mut text =
            String::from("Today's service log. I need a list of the requested callbacks.\n");
        let mut callbacks = String::new();
        let mut next = 0;
        for (index, row) in rows.iter().enumerate() {
            while next < PICKUPS.len() && index == next * (rows.len() - 1) / (PICKUPS.len() - 1) {
                let (id, name, _, time) = PICKUPS[next];
                let dest = if grouped { &mut callbacks } else { &mut text };
                dest.push_str(&format!("CALL BACK: {name} at {time}, ticket {id}.\n"));
                next += 1;
            }
            text.push_str(row);
            text.push('\n');
        }
        text.push_str(&callbacks);
        text.push_str(
            "\nWhich customers asked for a call back? Return one line per CALL BACK entry, \
             in any order, without a header. Use this format: ticket ID | customer | time (HH:MM)",
        );
        text
    }

    fn callback_check(answer: &str, first: bool) -> Value {
        let expected = PICKUPS
            .iter()
            .filter(|(_, name, ..)| first || *name == "Stone Creek")
            .map(|(id, name, _, time)| {
                let time = if first { *time } else { "15:05" };
                format!("{id}|{name}|{time}")
            })
            .collect::<Vec<_>>();
        let rows = answer_rows(answer);
        let missing = expected.iter().filter(|row| !rows.contains(row)).count();
        let unique = rows.iter().collect::<std::collections::HashSet<_>>().len();
        let exact = rows.len() == expected.len() && missing == 0 && unique == rows.len();
        json!({"status":if exact {"exact_rows"} else {"flagged"},
               "expected_rows":expected.len(), "actual_rows":rows.len(),
               "missing_or_changed":missing,"duplicates":rows.len()-unique,
               "order_required":false,"semantic_approval":false})
    }

    #[test]
    fn callbacks_require_every_entry_even_when_order_is_free() {
        for n in [3, 245, 3640, 8020, 15930] {
            let original = manifest(n);
            let log = callback_request(&original, false);
            let grouped = callback_request(&original, true);
            let mut inventory: Vec<_> = log.lines().collect();
            let mut reordered: Vec<_> = grouped.lines().collect();
            assert_eq!(inventory.first(), reordered.first());
            assert_eq!(inventory.last(), reordered.last());
            assert!(reordered[n + 1..n + 1 + PICKUPS.len()]
                .iter()
                .all(|line| line.starts_with("CALL BACK: ")));
            inventory.sort_unstable();
            reordered.sort_unstable();
            assert_eq!(inventory, reordered);
            let lines = log.lines().collect::<Vec<_>>();
            assert_eq!(
                lines.iter().filter(|s| s.starts_with("CALL BACK:")).count(),
                PICKUPS.len()
            );
            assert_eq!(lines.iter().filter(|s| s.contains(", booking ")).count(), n);
            assert!(lines[1].contains("Laurel Orchard"));
            assert!(lines[lines.len() - 4].contains("Wildwood Park"));
            assert!(!log.contains("15:05"));
        }
        let mut list = PICKUPS.map(|(key, name, _, time)| format!("{key} | {name} | {time}"));
        list.reverse();
        let complete = list.join("\n");
        assert_eq!(callback_check(&complete, true)["status"], "exact_rows");
        assert_eq!(
            callback_check(&(complete.clone() + "\nextra"), true)["status"],
            "flagged"
        );
        assert_eq!(
            callback_check(&complete.replace("K520", "K521"), true)["status"],
            "flagged"
        );
        list[0] = list[1].clone();
        let bad = callback_check(&list.join("\n"), true);
        assert_eq!(bad["duplicates"], 1);
        assert_eq!(bad["missing_or_changed"], 1);
        assert_eq!(
            callback_check("K520 | Stone Creek | 15:05<|im_end|>", false)["status"],
            "exact_rows"
        );
        assert_eq!(
            callback_check("K520 | Stone Creek | 14:35", false)["status"],
            "flagged"
        );
    }

    fn pickup_check(answer: &str, first: bool) -> Value {
        let rows = answer_rows(answer);
        let expected = PICKUPS
            .iter()
            .filter(|(id, ..)| first || *id == "K520")
            .map(|(id, name, n, time)| {
                let crates = if first { *n } else { 8 };
                format!("{id}|{name}|{crates}|{time}")
            })
            .collect::<Vec<_>>();
        let missing = expected.iter().filter(|line| !rows.contains(line)).count();
        let unique = rows.iter().collect::<std::collections::HashSet<_>>().len();
        json!({"status":if rows == expected {"exact_rows"} else {"flagged"},
               "expected_rows":expected.len(), "actual_rows":rows.len(),
               "missing_or_changed":missing, "duplicates": rows.len()-unique,
               "ordered_and_exact":rows == expected, "semantic_approval":false})
    }

    #[test]
    fn pickup_check_requires_every_field_and_order() {
        let mut labels = PICKUPS.map(|(id, name, n, time)| format!("{id} | {name} | {n} | {time}"));
        let correct = labels.join("\n");
        assert_eq!(pickup_check(&correct, true)["status"], "exact_rows");
        assert_eq!(
            pickup_check(&(correct.clone() + "\nextra"), true)["status"],
            "flagged"
        );
        labels.swap(2, 14);
        assert_eq!(pickup_check(&labels.join("\n"), true)["status"], "flagged");
        labels[1] = labels[0].clone();
        let dup = pickup_check(&labels.join("\n"), true);
        assert_eq!(dup["duplicates"], 1);
        assert_eq!(dup["missing_or_changed"], 1);
        assert_eq!(
            pickup_check("K520 | Stone Creek | 8 | 14:35<|im_end|>", false)["status"],
            "exact_rows"
        );
        assert_eq!(
            pickup_check("K520 | Stone Creek | 3 | 14:35", false)["status"],
            "flagged"
        );
        let input = pickup_request(&manifest(245));
        assert_eq!(input.matches(", booking ").count(), 245 + PICKUPS.len());
        assert!(!input.contains("K520|"));
    }

    fn check_layout(paths: &Value, storage: &str, prior: u64, appended: u64, retained: u64) {
        // Count each block independently of the implementation. One decode
        // step sees all complete pages outside the 8K recent window.
        let pages = |rows: u64| match storage {
            "q8_page128_bf16_ring" => rows.saturating_sub(8192) / 128,
            "bf16" => 0,
            _ => panic!("unknown KV layout"),
        };
        let first = prior + appended;
        let sealed = 16 * 128 * (pages(retained) - pages(prior));
        let read = 16 * (first + 1..=retained).map(pages).sum::<u64>();
        let blocks = 16 * (first + 1..=retained).filter(|&n| pages(n) > 0).count() as u64;
        for (key, expected) in [
            ("q8_prefix_pages", read),
            ("q8_prefix_blocks", blocks),
            ("q8_sealed_rows", sealed),
        ] {
            assert_eq!(paths[key].as_u64(), Some(expected), "unexpected {key}");
        }
        if storage == "q8_page128_bf16_ring" {
            assert_eq!(
                paths["q8_direct_blocks"].as_u64(),
                Some((retained - first) * 16 - blocks),
                "unexpected BF16-only work before sealing"
            );
            assert_eq!(
                paths["paired_value_blocks"].as_u64(),
                Some(blocks),
                "use the flat kernel only until the first Q8 page"
            );
        }
        let expanded = paths["q8_expanded_rows"].as_u64().unwrap();
        if pages(prior) != 0 {
            assert!(expanded >= pages(prior) * 128 * 16);
        }
        if pages(first) == 0 {
            assert_eq!(expanded, 0);
        }
    }

    fn turn(
        owner: &Owner,
        iteration: usize,
        ids: &[u32],
        prior: u64,
        tokenizer: &str,
        storage: &str,
        mode: &str,
    ) -> u64 {
        let contract = serde_json::to_vec(&json!({
            "schema_version":"lokai.qwen35_adaptive_completion.v1",
            "enabled":true,"min_decode_steps":1,"initial_decode_steps":LIMIT,
            "continuation_enabled":false,"stop_token_ids":[END],
            "harness_session":{
                "schema_version":"lokai.qwen35_hybrid_session.v1","enabled":true,
                "session_id":"dispatch_preview_local","iteration":iteration,
                "mode":if iteration==1 {"start"}else{"append"},"reset":iteration==1
            }
        }))
        .unwrap();
        let offsets = [0u64];
        let request = LokaiExecuteRequestV1 {
            header: LokaiAbiHeaderV1::new::<LokaiExecuteRequestV1>(),
            input: LokaiTokenRowsV1 {
                token_ids: ids.as_ptr(),
                token_count: ids.len() as u64,
                row_offsets: offsets.as_ptr(),
                row_count: 1,
                reserved: 0,
            },
            requested_steps: LIMIT,
            maximum_steps: LIMIT,
            topk_trace_width: 2,
            reserved_u32: 0,
            execution_flags: LOKAI_EXECUTION_FLAG_CAPTURE_OUTPUT_SHA256
                | LOKAI_EXECUTION_FLAG_CAPTURE_TOPK_TRACE
                | LOKAI_EXECUTION_FLAG_CAPTURE_TENSOR_TOUCH_TRACE
                | LOKAI_EXECUTION_FLAG_REQUIRE_NATIVE_WARDEN,
            work_unit_contract: bytes(&contract),
            work_unit_contract_sha256: Sha256::digest(&contract).into(),
            reserved: [0; 8],
        };
        let mut result = LokaiExecutionResultV1::empty();
        let start = Instant::now();
        let status = unsafe { execute_session(owner.0, &request, &mut result) };
        let seconds = start.elapsed().as_secs_f64();
        assert_eq!(status, LOKAI_RUNTIME_STATUS_OK);
        assert!(result.is_well_formed());
        assert_eq!(result.status, LOKAI_RUNTIME_STATUS_OK);
        assert!(result.output_token_count > 0 && result.output_token_count <= u64::from(LIMIT));
        // Copy only the output and receipt before returning the module's buffers.
        let output = unsafe {
            slice::from_raw_parts(result.output_token_ids, result.output_token_count as usize)
        }
        .to_vec();
        let payload =
            unsafe { slice::from_raw_parts(result.receipt.ptr, result.receipt.len as usize) }
                .to_vec();
        let token_hash = result.generated_token_ids_sha256;
        let receipt_hash = result.receipt_sha256;
        unsafe { release_result(owner.0, &mut result) };
        let token_bytes = output
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .collect::<Vec<u8>>();
        assert_eq!(token_hash, <[u8; 32]>::from(Sha256::digest(&token_bytes)));
        assert_eq!(receipt_hash, <[u8; 32]>::from(Sha256::digest(&payload)));
        let r: Value = serde_json::from_slice(&payload).unwrap();
        let timing = &r["timing"];
        let reused = &r["conversation_session"]["reused_rows"];
        let retained = r["cache_rows_after"].as_u64().unwrap();
        let appended = ids.len() as u64 + u64::from(iteration > 1);
        let prompt_us = timing["prefill_submission_us"].as_u64().unwrap()
            + timing["first_output_materialize_and_drain_us"]
                .as_u64()
                .unwrap();
        assert!(prompt_us > 0);
        let decoded =
            lokai_tokenizer::decode_token_ids_json(tokenizer, &json!(output).to_string()).unwrap();
        let answer: Value = serde_json::from_str(&decoded).unwrap();
        let text = answer["text"].as_str().unwrap();
        let review = match mode {
            "labels" => pickup_check(text, iteration == 1),
            "callbacks" | "callbacks-grouped" => callback_check(text, iteration == 1),
            _ => review_dispatch(text, iteration == 1, mode == "assisted" && iteration == 2),
        };
        let prompt_digest = text_digest(&serde_json::to_string(ids).unwrap());
        let output_digest = text_digest(&serde_json::to_string(&output).unwrap());
        println!(
            "{}",
            json!({
                "turn":iteration,"response":answer["text"],"output_ids_sha256":hex_digest(&token_hash),
                "answer_review":review, "prompt_ids_json_sha256":prompt_digest,
                "output_ids_json_sha256":output_digest,
                "input_rows":ids.len(),"appended_rows":appended,"reused_rows":reused,
                "retained_rows":retained,"prefill_including_drain_us":prompt_us,
                "prefill_rows_s":(appended as f64)*1e6/(prompt_us as f64),
                "decode_step_sum_us":timing["decode_step_sum_us"],
                "decode_steps":timing["decode_step_count"],"decode_steps_s":timing["decode_steps_per_second"],
                "wall_seconds":seconds,"stop":r["warden"]["terminated_by"],"paths":r["q1_executed_paths"],
                "precision":r["primary_kv_storage_dtype"],"prompt_chunk_max_rows":r["prompt_chunk_max_rows"]
            })
        );
        assert!(output.len() > 1);
        if std::env::var("LOKAI_DISPATCH_EXPECT_SM86").as_deref() == Ok("1") {
            check_sm86_execution(
                &r["q1_executed_paths"],
                output.len() as u64 - 1,
                r["prompt_chunk_count"].as_u64().unwrap(),
            );
        }
        assert_eq!(output.last(), Some(&END), "expected a natural stop");
        assert_eq!(r["primary_kv_storage_dtype"], storage);
        check_layout(&r["q1_executed_paths"], storage, prior, appended, retained);
        assert_eq!(r["native_token_loop"], true);
        assert_eq!(r["cross_request_kv_continuation"], true);
        assert_eq!(r["conversation_session"]["iteration"], iteration);
        assert_eq!(r["conversation_session"]["appended_rows"], appended);
        assert_eq!(r["conversation_session"]["stored_for_next_turn"], true);
        assert_eq!(r["warden"]["owner"], "lokai_model_qwen36::warden");
        assert_eq!(r["tensor_touch_trace"]["captured"], true);
        assert_eq!(r["topk_trace"]["captured"], true);
        assert_eq!(r["production_admission"], false);
        assert_eq!(timing["decode_step_count"], output.len() - 1);
        assert_eq!(reused.as_u64(), Some(prior));
        assert_eq!(retained, prior + appended + output.len() as u64 - 1);
        retained
    }

    fn dispatch_fixture() -> (usize, String, String, Vec<String>) {
        let fillers = std::env::var("LOKAI_DISPATCH_RECORDS")
            .map_or(245, |v| v.parse::<usize>().expect("invalid record count"));
        assert!(
            (3..=16_384).contains(&fillers),
            "expected 3 to 16384 distractor records for this fixture"
        );
        let note = manifest(fillers);
        let mode = std::env::var("LOKAI_DISPATCH_INPUT").unwrap_or_else(|_| "raw".into());
        let note = match mode.as_str() {
            "labels" => pickup_request(&note),
            "callbacks" | "callbacks-grouped" => {
                callback_request(&note, mode == "callbacks-grouped")
            }
            _ => note,
        };
        let request_sha = text_digest(&note);
        let questions = match mode.as_str() {
            "labels" => vec![note, PICKUP_EDIT.to_string()],
            "callbacks" | "callbacks-grouped" => vec![note, CALLBACK_EDIT.to_string()],
            "raw" => vec![note, EDIT.to_string()],
            "excerpt" => vec![with_excerpt(&note), EDIT.to_string()],
            "assisted" => assisted_questions(&note, fillers),
            _ => panic!("LOKAI_DISPATCH_INPUT must be raw, excerpt, assisted, labels, callbacks or callbacks-grouped"),
        };
        (fillers, mode, request_sha, questions)
    }

    #[test]
    #[ignore = "writes a synthetic first prompt to a new file for an external comparison"]
    fn export_dispatch_prompt() {
        use std::io::Write;
        let (records, mode, _, questions) = dispatch_fixture();
        let text = reference_prompt(&questions[0]);
        let path = std::env::var_os("LOKAI_DISPATCH_EXPORT_FIRST")
            .expect("set LOKAI_DISPATCH_EXPORT_FIRST to a new file");
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .expect("provide a new file for LOKAI_DISPATCH_EXPORT_FIRST");
        file.write_all(text.as_bytes()).unwrap();
        println!(
            "{}",
            json!({"records":records,"input":mode,
            "exported_first_prompt_sha256":text_digest(&text)})
        );
    }

    #[test]
    #[ignore = "requires a verified Bonsai Q1_G128 MLF pack and a compatible NVIDIA GPU"]
    fn retained_dispatch_on_cuda() {
        let root = std::path::PathBuf::from(
            std::env::var_os("LOKAI_BONSAI_Q1_PACK_ROOT").expect("set LOKAI_BONSAI_Q1_PACK_ROOT"),
        );
        let tokenizer = root.join("tokenizer.json");
        let tokenizer = tokenizer.to_str().expect("tokenizer path must be UTF-8");
        let (fillers, mode, request_sha, questions) = dispatch_fixture();
        let prompts = questions
            .iter()
            .enumerate()
            .map(|(i, question)| prompt_ids(tokenizer, question.trim_end(), i == 0))
            .collect::<Vec<_>>();
        let layout = std::env::var("LOKAI_DISPATCH_KV").unwrap_or_else(|_| "bf16".into());
        let minimum = match layout.as_str() {
            "bf16" => 16_384,
            "q8_page128_bf16_ring" => 65_536,
            _ => panic!("LOKAI_DISPATCH_KV must be bf16 or q8_page128_bf16_ring"),
        };
        let rows = prompts.iter().map(Vec::len).sum::<usize>();
        // Reserve room for the final answer. Check the actual retained length
        // before each append instead of assuming every answer hits LIMIT.
        assert!(
            rows + LIMIT as usize <= 262_144,
            "fixture exceeds tiled context capacity"
        );
        let capacity = (rows + prompts.len() * LIMIT as usize)
            .next_power_of_two()
            .clamp(minimum, 262_144);
        let opening = Instant::now();
        let (payload, phase, hash, _) =
            pack_activation_with_layout(&root, capacity as u64, &layout);
        let open = LokaiSessionOpenV1 {
            header: LokaiAbiHeaderV1::new::<LokaiSessionOpenV1>(),
            request_id: bytes(b"bonsai-preview-dispatch"),
            model_id: bytes(BONSAI_MODEL_ID.as_bytes()),
            backend_id: bytes(CUDA_BACKEND_ID.as_bytes()),
            runtime_payload_handle: bytes(&payload),
            sealed_phase_a_contract: bytes(&phase),
            sealed_phase_a_contract_sha256: hash,
            phase_a_epoch: 1,
            module_policy_flags: 0,
            reserved: [0; 8],
        };
        let mut handle = ptr::null_mut();
        assert_eq!(
            unsafe { create_session(&open, &mut handle) },
            LOKAI_RUNTIME_STATUS_OK
        );
        assert!(!handle.is_null());
        let owner = Owner(handle);
        println!(
            "{}",
            json!({"scope":"developer_test_only","activation_seconds":opening.elapsed().as_secs_f64(),
            "request_sha256":if mode == "assisted" {
                vec![request_sha.clone(), text_digest(RECALL), text_digest(ASSISTED_EDIT)]
            } else { vec![request_sha.clone(), text_digest(&questions[1])] },
            "original_request_sha256":request_sha,"user_content_sha256":questions.iter()
                .map(|q|text_digest(q.trim_end())).collect::<Vec<_>>(),
            "first_user_content_sha256":text_digest(questions[0].trim_end()),
            "capacity_rows":capacity,"input":mode,"records":fillers,"module_build_sha256":hex_digest(&crate::MODULE_BUILD_SHA256)})
        );
        let mut prior = 0;
        for (i, ids) in prompts.iter().enumerate() {
            let needed = prior + ids.len() as u64 + u64::from(i > 0) + u64::from(LIMIT);
            assert!(
                needed <= capacity as u64,
                "turn {} needs {needed} rows, capacity {capacity}",
                i + 1
            );
            prior = turn(&owner, i + 1, ids, prior, tokenizer, &layout, &mode);
        }
    }
}
