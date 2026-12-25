//! A single image uses physical cache rows and separate interleaved rotary positions.
//! Text following the image resumes after its longest merged spatial axis.

use crate::executor::ExecutorError;

pub const IMAGE: u32 = 248_056;
pub const START: u32 = 248_053;
pub const END: u32 = 248_054;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ImageLayout {
    first: usize,
    height: usize,
    width: usize,
}

impl ImageLayout {
    pub fn from_prompt(ids: &[u32], grid: [usize; 3]) -> Result<Self, ExecutorError> {
        let invalid = ExecutorError::InvalidState("invalid image patch grid");
        let [t, h, w] = grid;
        if t != 1 || h == 0 || w == 0 || h % 2 != 0 || w % 2 != 0 {
            return Err(invalid);
        }
        let rows = (h / 2).checked_mul(w / 2).ok_or(invalid)?;
        let first = ids
            .iter()
            .position(|&id| id == IMAGE)
            .ok_or(ExecutorError::InvalidState("missing image rows"))?;
        let last = first
            .checked_add(rows)
            .ok_or(ExecutorError::InvalidState("image extent overflow"))?;
        if first == 0
            || last >= ids.len()
            || ids[first - 1] != START
            || ids[last] != END
            || ids[first..last].iter().any(|&id| id != IMAGE)
            || ids[..first - 1]
                .iter()
                .chain(&ids[last + 1..])
                .any(|&id| matches!(id, IMAGE | START | END | 248_057))
        {
            return Err(ExecutorError::InvalidState(
                "expected a single delimited image",
            ));
        }
        Ok(Self {
            first,
            height: h / 2,
            width: w / 2,
        })
    }

    pub fn merged_shape(self) -> [usize; 3] {
        [self.first, self.height, self.width]
    }

    pub fn rows(self) -> usize {
        self.height * self.width
    }

    pub fn row_delta(self) -> usize {
        self.rows() - self.height.max(self.width)
    }

    pub fn position(self, physical: usize, pair: usize) -> usize {
        if physical < self.first {
            return physical;
        }
        let offset = physical - self.first;
        if offset >= self.rows() {
            return physical - self.row_delta();
        }
        self.first
            + match pair % 3 {
                1 => offset / self.width,
                2 => offset % self.width,
                _ => 0,
            }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct ImagePrompt {
    pub layout: ImageLayout,
    values: Vec<f32>,
}

impl ImagePrompt {
    pub fn new(layout: ImageLayout, width: usize, values: Vec<f32>) -> Result<Self, ExecutorError> {
        if width == 0
            || layout.rows().checked_mul(width) != Some(values.len())
            || values.iter().any(|v| !v.is_finite())
        {
            return Err(ExecutorError::InvalidState("invalid image embeddings"));
        }
        Ok(Self { layout, values })
    }

    pub fn overlay(
        &self,
        offset: usize,
        ids: &[u32],
        width: usize,
        embeddings: &mut [f32],
    ) -> Result<(), ExecutorError> {
        let first = self.layout.first;
        let end = first + self.layout.rows();
        let lo = first.max(offset);
        let hi = end.min(offset.saturating_add(ids.len()));
        if lo >= hi {
            return Ok(());
        }
        if self.values.is_empty()
            || ids[lo - offset..hi - offset].iter().any(|&id| id != IMAGE)
            || self.layout.rows().checked_mul(width) != Some(self.values.len())
            || ids.len().checked_mul(width) != Some(embeddings.len())
        {
            return Err(ExecutorError::InvalidState(
                "image embedding window mismatch",
            ));
        }
        embeddings[(lo - offset) * width..(hi - offset) * width]
            .copy_from_slice(&self.values[(lo - first) * width..(hi - first) * width]);
        Ok(())
    }

    pub fn finish(&mut self, seen: usize) -> Result<(), ExecutorError> {
        if seen <= self.layout.first + self.layout.rows() {
            return Err(ExecutorError::InvalidState("incomplete image prefill"));
        }
        self.values = Vec::new();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const IDS: [u32; 11] = [
        5, START, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, IMAGE, END, 9, 10,
    ];

    #[test]
    fn overlay_and_positions_survive_every_chunk_boundary() {
        let layout = ImageLayout::from_prompt(&IDS, [1, 4, 6]).unwrap();
        assert_eq!(layout.row_delta(), 3);
        assert_eq!(layout.merged_shape(), [2, 2, 3]);
        for (row, expected) in [
            [0, 0, 0],
            [1, 1, 1],
            [2, 2, 2],
            [2, 2, 3],
            [2, 2, 4],
            [2, 3, 2],
            [2, 3, 3],
            [2, 3, 4],
            [5, 5, 5],
            [6, 6, 6],
            [7, 7, 7],
            [8, 8, 8],
        ]
        .iter()
        .enumerate()
        {
            for pair in 0..32 {
                assert_eq!(layout.position(row, pair), expected[pair % 3]);
            }
        }
        for stride in 1..=IDS.len() {
            let data: Vec<_> = (1..=12).map(|x| x as f32).collect();
            let mut image = ImagePrompt::new(layout, 2, data.clone()).unwrap();
            let mut actual = vec![0.0; IDS.len() * 2];
            for (index, chunk) in IDS.chunks(stride).enumerate() {
                let off = index * stride;
                image
                    .overlay(off, chunk, 2, &mut actual[off * 2..(off + chunk.len()) * 2])
                    .unwrap();
            }
            assert_eq!(&actual[4..16], data);
            assert_eq!(&actual[..4], [0.0; 4]);
            assert_eq!(&actual[16..], [0.0; 6]);
            assert!(image.finish(6).is_err());
            image.finish(11).unwrap();
            assert_eq!(image.values.capacity(), 0);
            assert_eq!(image.layout.position(12, 0), 9);
            assert!(image.overlay(2, &[IMAGE], 2, &mut [0.0, 0.0]).is_err());
        }
        let tall = ImageLayout::from_prompt(&IDS, [1, 6, 4]).unwrap();
        assert_eq!(tall.position(7, 1), 4);
        assert_eq!(tall.position(7, 2), 3);
        assert_eq!(tall.position(8, 2), 5);
    }

    #[test]
    fn invalid_modality_grid_spans_and_embeddings_fail_before_execution() {
        for grid in [
            [0, 4, 6],
            [2, 2, 6],
            [1, 5, 6],
            [1, 4, 4],
            [1, 0, 6],
            [1, usize::MAX - 1, usize::MAX - 1],
        ] {
            assert!(ImageLayout::from_prompt(&IDS, grid).is_err());
        }
        for i in 0..IDS.len() {
            let mut bad = IDS;
            bad[i] = if matches!(bad[i], START | END | IMAGE) {
                9
            } else {
                IMAGE
            };
            assert!(ImageLayout::from_prompt(&bad, [1, 4, 6]).is_err());
        }
        let layout = ImageLayout::from_prompt(&IDS, [1, 4, 6]).unwrap();
        assert!(ImagePrompt::new(layout, 4, vec![0.; 6]).is_err());
        assert!(ImagePrompt::new(layout, 2, vec![f32::NAN; 12]).is_err());
    }
}
