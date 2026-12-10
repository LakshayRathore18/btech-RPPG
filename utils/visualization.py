"""Stage figures rendered from measured arrays and diagnostics."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import MaxNLocator
from scipy.signal import sosfreqz

import config as cfg
from pipeline.stage02_superpixel_segmentation import boundary_overlay
from pipeline.stage06_pos_signal_extraction import filter_sections

GROUP = ("#0072b2", "#d55e00", "#009e73", "#cc79a7", "#e69f00", "#332288", "#44aa99", "#882255")
CHANNEL = ("#bd362f", "#008553", "#376eac")
PRINT_DPI = 300


def save(fig, path):
    fig.savefig(path, dpi=PRINT_DPI, facecolor="white")
    plt.close(fig)


def panels(rows=1, cols=1, *, size=(8, 4)):
    return plt.subplots(rows, cols, figsize=size, layout="constrained", squeeze=False)


def axes(ax, title, xlabel="", ylabel=""):
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
    ax.grid(alpha=.2)
    ax.set_axisbelow(True)


def image(ax, pixels, title, **kwargs):
    ax.set_title(title)
    ax.set_axis_off()
    ax.imshow(pixels, **kwargs)


def unavailable(ax, text):
    ax.text(.5, .5, text, ha="center", va="center", transform=ax.transAxes)


def legend(ax):
    if ax.get_legend_handles_labels()[0]:
        ax.legend(frameon=False, fontsize="small")


def spatial_figures(paths, samples, rgb, area, centres, weights):
    index, time, frame, labels = samples[0]
    original = frame[:, :, ::-1]
    boundary = boundary_overlay(frame, labels)[:, :, ::-1]
    mean_colour = np.rint(rgb).astype(np.uint8)[labels]
    subtitle = f"Frame {index}  |  {time:.3f} s"
    plt.imsave(paths[0] / "original_frame.png", original, dpi=PRINT_DPI)
    plt.imsave(paths[1] / "boundary_overlay.png", boundary, dpi=PRINT_DPI)
    plt.imsave(paths[2] / "mean_superpixel_colours.png", mean_colour, dpi=PRINT_DPI)
    np.save(paths[1] / "label_map.npy", labels, allow_pickle=False)
    fig, grid = panels(1, len(samples), size=(3 * len(samples), 3))
    for ax, (i, t, pixels, _) in zip(grid.flat, samples, strict=True):
        image(ax, pixels[:, :, ::-1], f"Frame {i}  |  {t:.3f} s")
    save(fig, paths[0] / "sample_frames.png")
    fig, grid = panels(1, 3, size=(12, 4))
    fig.suptitle(subtitle)
    image(grid[0, 0], original, "Original")
    image(grid[0, 1], boundary, f"SLIC boundaries ({len(area)} regions)")
    image(grid[0, 2], labels, "Local label map", cmap="turbo", interpolation="nearest")
    save(fig, paths[1] / "segmentation.png")
    fig, grid = panels()
    ax = grid[0, 0]
    ax.hist(area, bins="auto", color=GROUP[0])
    axes(ax, f"Superpixel area  |  {subtitle}", "Area (pixels)", "Region count")
    save(fig, paths[2] / "area_distribution.png")

    rgb_palette = np.array([matplotlib.colors.to_rgb(colour) for colour in GROUP])
    region_group = np.full(len(rgb), -1)
    if len(centres):
        valid = np.isfinite(weights).all(axis=1)
        region_group[valid] = weights[valid].argmax(axis=1)
    membership = region_group[labels]
    overlay = original / 255.
    active = membership >= 0
    overlay[active] = .45 * overlay[active] + .55 * rgb_palette[membership[active]]
    plt.imsave(paths[3] / "max_membership_overlay.png", overlay, dpi=PRINT_DPI)
    fig, grid = panels(1, 3, size=(12, 4.1))
    fig.suptitle(f"Spatial segmentation and colour grouping  |  {subtitle}")
    image(grid[0, 0], boundary, f"SLIC • {len(area)} spatial regions")
    image(grid[0, 1], overlay, f"Maximum membership • {len(centres)} colour groups")
    if len(centres):
        strength = np.max(weights, axis=1)[labels]
        image(grid[0, 2], strength, "Largest soft weight per region", cmap="viridis",
              vmin=0, vmax=1, interpolation="nearest")
        fig.colorbar(grid[0, 2].images[0], ax=grid[0, 2], shrink=.7, label="Membership weight")
    else:
        grid[0, 2].set_axis_off()
        unavailable(grid[0, 2], "No calibrated groups")
    save(fig, paths[3] / "segmentation_and_colour_groups.png")
    for kind, name in (("mask", "max_membership_masks"), ("soft", "soft_membership_heatmaps")):
        fig, grid = panels(2, 4, size=(12, 6))
        fig.suptitle(f"{'Maximum-membership display' if kind == 'mask' else 'Soft membership'}  |  {subtitle}")
        for g, ax in enumerate(grid.flat):
            if g >= len(centres):
                ax.set_axis_off()
                unavailable(ax, f"Group {g} unavailable")
                continue
            values = (membership == g) if kind == "mask" else weights[:, g][labels]
            image(ax, values, f"Group {g}", cmap="gray" if kind == "mask" else "viridis",
                  vmin=0, vmax=1, interpolation="nearest")
        if kind == "soft" and len(centres):
            fig.colorbar(grid[0, 0].images[0], ax=grid, shrink=.7, label="Membership weight")
        save(fig, paths[3] / f"{name}.png")
    fig, grid = panels(2, 4, size=(10, 4))
    fig.suptitle("Calibration chromaticity prototypes")
    for g, ax in enumerate(grid.flat):
        if g < len(centres):
            q = centres[g]
            image(ax, np.tile(q / q.max(), (1, 1, 1)), f"Group {g}  |  RGB proportions")
            ax.set_xlabel("")
        else:
            ax.set_axis_off()
            unavailable(ax, f"Group {g} unavailable")
    save(fig, paths[3] / "prototype_swatches.png")
    return original, boundary, mean_colour, overlay


def plot_rgb(ax, time, rgb):
    for c, label in enumerate("RGB"):
        ax.plot(time, rgb[:, c], color=CHANNEL[c], label=label, linewidth=.9)


def temporal_figures(paths, time, signals, pulses, group, fps):
    fig, grid = panels(4, 2, size=(12, 10))
    for g, ax in enumerate(grid.flat):
        axes(ax, f"Group {g}", "Decoder time (s)", "RGB value")
        if g < signals.rgb.shape[1]:
            plot_rgb(ax, time, signals.rgb[:, g])
    legend(grid[0, 0])
    save(fig, paths[4] / "all_group_rgb.png")
    fig, grid = panels()
    ax = grid[0, 0]
    if group is not None:
        plot_rgb(ax, time, signals.rgb[:, group])
    axes(ax, f"Group {group} RGB" if group is not None else "Group RGB unavailable", "Decoder time (s)", "RGB value")
    legend(ax)
    save(fig, paths[4] / "individual_group_rgb.png")
    fig, grid = panels(2, 1, size=(9, 6))
    area, availability = grid[:, 0]
    for g in range(signals.rgb.shape[1]):
        area.plot(time, signals.area[:, g], color=GROUP[g], label=f"Group {g}", linewidth=.9)
        availability.fill_between(time, g, g + .8, where=signals.valid[:, g], color=GROUP[g], step="post")
    axes(area, "Soft group area", "Decoder time (s)", "Weighted area (pixels)")
    axes(availability, "Available group RGB observations", "Decoder time (s)", "Group")
    availability.set_yticks(np.arange(len(pulses)) + .4, np.arange(len(pulses)))
    legend(area)
    save(fig, paths[4] / "group_area_and_availability.png")

    fig, grid = panels(4, 1, size=(9, 10))
    norm, raw, filtered, candidate = grid[:, 0]
    for ax, title, unit in zip(grid[:, 0], ("Normalized RGB", "POS projections", "Filtered projections",
                                            "Centered candidate pulse"), ("RGB ratio", "Amplitude (a.u.)",
                                                                          "Amplitude (a.u.)", "Amplitude (a.u.)")):
        axes(ax, title, "Decoder time (s)", unit)
    block = pulses[group].block if group is not None else None
    if block is not None:
        t = time[block.start:block.start + len(block.normalized)]
        fig.suptitle(f"Group {group}, block starting at frame {block.start}  |  {t[0]:.3f} s")
        plot_rgb(norm, t, block.normalized)
        for c, label in enumerate(("X", "Y")):
            raw.plot(t, block.projections[c], label=label, color=GROUP[c])
            filtered.plot(t, block.filtered[c], label=label, color=GROUP[c])
        candidate.plot(t, block.pulse, color=GROUP[group], label=f"α = {block.alpha:.3g}")
    else:
        unavailable(candidate, "No usable POS block")
    for ax in (norm, raw, filtered, candidate):
        legend(ax)
    save(fig, paths[5] / "pos_block.png")

    fig, grid = panels(2, 1, size=(10, 7))
    pulse_ax, alpha_ax = grid[:, 0]
    for g, pulse in enumerate(pulses):
        pulse_ax.plot(time, pulse.filtered, color=GROUP[g], linewidth=.85, label=f"Group {g}")
        alpha_ax.plot(time, pulse.alpha, color=GROUP[g], linewidth=.85)
    axes(pulse_ax, "Final group pulse signals", "Decoder time (s)", "Amplitude (a.u.)")
    axes(alpha_ax, "POS alpha by block start", "Decoder time (s)", "α (ratio)")
    legend(pulse_ax)
    save(fig, paths[5] / "pulses_and_alpha.png")
    save_path = paths[5] / "alpha.csv"
    np.savetxt(save_path, np.column_stack([time, *(p.alpha for p in pulses)]), delimiter=",",
               header="seconds" + "".join(f",group_{g}" for g in range(len(pulses))), comments="")

    fig, grid = panels()
    ax = grid[0, 0]
    for sections, label, colour in zip(filter_sections(fps), ("Projection filter", "Final filter"), GROUP):
        f, response = sosfreqz(sections, worN=2048, fs=fps)
        ax.plot(f, 20 * np.log10(np.maximum(abs(response)**2, 1e-12)), label=label, color=colour)
    ax.axvspan(*cfg.BAND_HZ, color="#dddddd", alpha=.35)
    axes(ax, "Forward–backward Butterworth response", "Frequency (Hz)", "Magnitude (dB)")
    ax.set(xlim=(0, min(fps / 2, 7)), ylim=(-100, 3))
    legend(ax)
    save(fig, paths[5] / "butterworth_response.png")


def draw_spectra(ax, items, *, density=False):
    for g, psd in items.items():
        ax.plot(psd.frequency, psd.density if density else psd.mass, color=GROUP[g], label=f"Group {g}")
    if not items:
        unavailable(ax, "No eligible group spectra")


def draw_aggregate(ax, aggregate, row, weighted=False):
    if aggregate.power is not None:
        ax.plot(cfg.GRID, aggregate.power, color="#222222", label="Combined")
        if row["predicted_bpm"] is not None:
            ax.scatter(row["peak_hz"], row["peak_mass"], color=GROUP[1], zorder=4,
                       label=f'{row["peak_hz"]:.2f} Hz  |  {row["predicted_bpm"]:.1f} BPM')
    elif not weighted:
        unavailable(ax, "Combined spectrum unavailable")
    if row["predicted_bpm"] is None and not weighted:
        ax.set_title(f'Abstained · {row["reason"].replace("_", " ")}')


def draw_rates(ax, rows, reference=False):
    for grid, color in zip((grid for grid, _ in cfg.GRID_ANCHORS), GROUP):
        selected = [r for r in rows if r["grid"] == grid]
        time = [float(r["window_center_seconds"]) for r in selected]
        ax.plot(time, [r["predicted_bpm"] for r in selected], "-o", color=color, label=f"{grid.title()} estimate")
        if reference:
            ax.plot(time, [r["reference_bpm"] for r in selected], "--s", color=color, alpha=.7,
                    label=f"{grid.title()} contact FFT")
        missing = [t for t, r in zip(time, selected, strict=True) if r["predicted_bpm"] is None]
        if missing:
            ax.plot(missing, [.03] * len(missing), "x", transform=ax.get_xaxis_transform(), color=color,
                    label=f"{grid.title()} abstention")
    legend(ax)


def spectral_figures(paths, items, aggregate, row, rows, group, label):
    fig, grid = panels(2, 1, size=(9, 7))
    all_ax, single = grid[:, 0]
    axes(all_ax, f"Eligible group spectra  |  {label}", "Frequency (Hz)", "Normalized bin mass")
    axes(single, f"Group {group} power spectrum" if group in items else "Individual group spectrum unavailable",
         "Frequency (Hz)", "Power density (a.u.²/Hz)")
    draw_spectra(all_ax, items)
    draw_spectra(single, {group: items[group]} if group in items else {}, density=True)
    if group in items:
        single.axvline(items[group].peak["peak_hz"], color="#222222", linestyle="--", label="Dominant bin")
    legend(all_ax)
    legend(single)
    save(fig, paths[6] / "frequency_spectra.png")

    fig, grid = panels(2, 1, size=(9, 7))
    weights, power = grid[:, 0]
    for g, spec in items.items():
        weights.bar(g - .17, spec.concentration, width=.32, color=GROUP[g])
        if g in aggregate.weights:
            weights.bar(g + .17, aggregate.weights[g], width=.32, color=GROUP[g], hatch="//")
            power.plot(cfg.GRID, aggregate.weights[g] * spec.common, color=GROUP[g], alpha=.7)
    axes(weights, f"Group concentration (solid) and weight (hatched)  |  {label}", "Group", "Fraction")
    weights.set_xticks(np.arange(cfg.CENTRE_COUNT))
    axes(power, "Weighted group spectra and combined spectral mass", "Frequency (Hz)", "Common-grid mass")
    draw_aggregate(power, aggregate, row)
    legend(power)
    save(fig, paths[7] / "spectral_aggregation.png")

    fig, grid = panels(2, 1, size=(9, 7))
    peak_ax, hr_ax = grid[:, 0]
    axes(peak_ax, f"Aggregate peak selection  |  {label}", "Frequency (Hz)", "Common-grid mass")
    draw_aggregate(peak_ax, aggregate, row)
    legend(peak_ax)
    axes(hr_ax, "Window-level heart rate", "Window center (s)", "Heart rate (BPM)")
    draw_rates(hr_ax, rows)
    save(fig, paths[8] / "heart_rate.png")


def save_prediction_visuals(paths, complete, samples, frame_observations, clock, centres, membership,
                            signals, pulses, windows, rows, groups, aggregates, fps):
    frame_rgb, area = frame_observations
    pixels = spatial_figures(paths, samples, frame_rgb, area, centres, membership)
    window = windows[0]
    view = slice(window.first, window.stop)
    label = f"{window.grid.title()} [{window.start:g}, {window.end:g}) s"
    items = {g: spec for g, (_, spec, _) in enumerate(groups[0]) if spec is not None}
    group = next(iter(items), next((g for g, p in enumerate(pulses) if p.block is not None), None))
    time = clock[:, 0]
    temporal_figures(paths, time, signals, pulses, group, fps)
    spectral_figures(paths, items, aggregates[0], rows[0], rows, group, label)

    fig, grid = panels(3, 3, size=(14, 10))
    fig.suptitle(f"Contactless heart rate from colour-grouped superpixels  |  {label}")
    for ax, pixels_at_stage, title in zip(
            list(grid.flat)[:4], pixels, ("Native frame", "SLIC boundaries", "Mean superpixel colours", "Maximum membership")):
        image(ax, pixels_at_stage, f"{title} (frame {samples[0][0]})")
    rgb_ax, pulse_ax, fft_ax, aggregate_ax, rate_ax = list(grid.flat)[4:]
    axes(rgb_ax, f"Temporal RGB · group {group}" if group is not None else "Temporal RGB", "Decoder time (s)", "RGB")
    if group is not None:
        plot_rgb(rgb_ax, time[view], signals.rgb[view, group])
    legend(rgb_ax)
    axes(pulse_ax, "Eligible group pulse signals", "Decoder time (s)", "Amplitude (a.u.)")
    for g in items:
        pulse_ax.plot(time[view], pulses[g].filtered[view], color=GROUP[g], linewidth=.85)
    axes(fft_ax, "Group FFT spectra", "Frequency (Hz)", "Bin mass")
    draw_spectra(fft_ax, items)
    if items:
        fft_ax.legend(frameon=False, fontsize="x-small", ncols=2)
    axes(aggregate_ax, "Combined spectrum and selected peak", "Frequency (Hz)", "Common-grid mass")
    draw_aggregate(aggregate_ax, aggregates[0], rows[0])
    legend(aggregate_ax)
    axes(rate_ax, "Heart rate by window", "Window center (s)", "BPM")
    draw_rates(rate_ax, rows)
    save(fig, complete / "complete_pipeline_visual.png")
    save_flowchart(complete / "methodology_flowchart.svg", samples[0], len(area),
                   len(centres), group, label, len(items), rows[0], fps)


def save_flowchart(path, sample, region_count, prototype_count, group, window_label, contributors, row, fps):
    """Label the method with the frame and analysis window used in the figures."""
    index, timestamp, frame, _ = sample
    height, width = frame.shape[:2]
    bpm = row["predicted_bpm"]
    outcome = (f'{row["peak_hz"]:.2f} Hz → {bpm:.1f} BPM' if bpm is not None
               else "Abstained in this window")
    boxes = (
        ("Native video", f"{width} × {height} px · {fps:.5g} FPS"),
        ("Lab SLIC", f"{region_count} regions in frame {index}"),
        ("Superpixel RGB and area", f"Original pixels at {timestamp:.3f} s"),
        ("Soft colour grouping", f"{prototype_count} fixed chromaticity prototypes"),
        ("Temporal group RGB", f"Representative group {group}" if group is not None else "Group RGB unavailable"),
        ("POS pulse extraction", "Filtered X and Y · overlap-add"),
        ("Hann FFT spectra", f"{contributors} eligible groups"),
        ("Spectral aggregation", "Concentration-weighted power"),
        ("Peak and heart rate", outcome),
    )
    with plt.rc_context({"svg.fonttype": "none"}):
        fig, grid = panels(size=(10, 5.1))
        ax = grid[0, 0]
        ax.set(xlim=(0, 10), ylim=(0, 5.1))
        ax.set_axis_off()
        fig.suptitle(f"Colour-grouped superpixel pipeline\n{window_label}", fontsize=14, fontweight="semibold")
        positions = [(x, y) for y, xs in ((4.1, (1.65, 5, 8.35)), (2.55, (8.35, 5, 1.65)),
                                         (1., (1.65, 5, 8.35))) for x in xs]
        for i, ((title, detail), (x, y)) in enumerate(zip(boxes, positions, strict=True)):
            fill = ("#eff5fa", "#edf6f3", "#fff4e4")[i // 3]
            ax.add_patch(FancyBboxPatch((x - 1.43, y - .53), 2.86, 1.06,
                                       boxstyle="round,pad=.04,rounding_size=.09",
                                       facecolor=fill, edgecolor="#466174", linewidth=.9))
            ax.text(x, y + .15, title, ha="center", va="center", fontsize=10.5, fontweight="semibold")
            ax.text(x, y - .17, detail, ha="center", va="center", fontsize=9, color="#314652")
        for (x1, y1), (x2, y2) in zip(positions[:-1], positions[1:], strict=True):
            dx, dy = np.sign(x2 - x1), np.sign(y2 - y1)
            ax.annotate("", xy=(x2 - 1.51 * dx, y2 - .61 * dy),
                        xytext=(x1 + 1.51 * dx, y1 + .61 * dy),
                        arrowprops=dict(arrowstyle="-|>", color="#466174", linewidth=1.05))
        save(fig, path)


def save_evaluation_visuals(path, rows, metrics):
    fig, grid = panels(2, 2, size=(12, 8))
    rates, errors, distribution, coverage = grid.flat
    draw_rates(rates, rows, reference=True)
    axes(rates, "Estimate and contact FFT", "Window center (s)", "Heart rate (BPM)")
    signed = [r["signed_error_bpm"] for r in rows if r["signed_error_bpm"] is not None]
    bins = np.histogram_bin_edges(signed, bins="auto") if signed else None
    for g, summary in enumerate(metrics):
        grid_name = summary["grid"]
        match = [r for r in rows if r["grid"] == grid_name and r["absolute_error_bpm"] is not None]
        if match:
            errors.plot([float(r["window_center_seconds"]) for r in match],
                        [r["absolute_error_bpm"] for r in match], "o", color=GROUP[g], label=grid_name.title())
            distribution.hist([r["signed_error_bpm"] for r in match], color=GROUP[g], bins=bins,
                              histtype="step", linewidth=1.5, linestyle=("-", "--")[g], label=grid_name.title())
    axes(errors, "Absolute error on supported windows", "Window center (s)", "Error (BPM)")
    errors.set_ylim(0, max(1., errors.get_ylim()[1]))
    axes(distribution, "Signed error distribution", "Estimate minus contact FFT (BPM)", "Window count")
    distribution.yaxis.set_major_locator(MaxNLocator(integer=True))
    if not signed:
        unavailable(distribution, "No jointly supported windows")
    legend(errors)
    legend(distribution)
    counts = ("planned", "predicted", "reference_supported", "jointly_supported", "within_5_bpm")
    for i, name in enumerate(counts):
        coverage.bar(np.arange(len(metrics)) + (i - 2) * .15, [r[name] for r in metrics],
                     width=.14, label=name.replace("_", " "), color=GROUP[i])
    coverage.set_xticks(np.arange(len(metrics)), [r["grid"].title() for r in metrics])
    axes(coverage, "Coverage and within-5 BPM", ylabel="Window count")
    coverage.yaxis.set_major_locator(MaxNLocator(integer=True))
    coverage.legend(frameon=False, fontsize="small", ncols=2, loc="upper center", bbox_to_anchor=(.5, -.11))
    save(fig, path / "evaluation.png")
