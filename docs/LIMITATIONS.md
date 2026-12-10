# Limitations

- This is an offline research implementation. Zero-phase filters and full group support require future frames within the recording. Window-level rates have limited temporal resolution.
- Coherent colour changes from illumination, motion or background can yield plausible rates without a physiological pulse. The fixed pulse-free synthetic test contains a 1.12 Hz nuisance and preserves a false estimate of 67.8 BPM.
- Full-frame pooling admits background regions. Low group area, missing observations, irregular decoder timestamps, flat signals and competing peaks can reduce available estimates.
- Contact and video clocks are rebased separately. Physical synchronization and the recording-to-reference pairing are external acquisition assumptions. No time shift is fitted to reference errors.
- The five development recordings provide limited evidence. Subject independence is unverified, and the 20-second windows with 10-second strides share frames within a grid and across the two grids.
- Native FFT spacing is approximately 3 BPM for a 20-second window, and can be coarser after support trimming. The 0.6 BPM common-grid increment is a display and aggregation sampling interval.
- Window-level estimates have not established independently validated performance, clinical readiness or faithful physiological waveform recovery.
