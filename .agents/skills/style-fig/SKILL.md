---
name: style-fig
description: Figure conventions for experiment reports. Configuration for latent-space plots, how to draw hyperspheres and RGB-cubes, data-colored marks, smooth-step token sequence charts, marker shapes and ghosts, when (rarely) to use a heatmap, grading clouds, sublines (per-token series drawn under the text), theming, captions and nested sub-figures, plus HTML result-table and color-swatch conventions. Use when drawing or revising any figure, writing a figure or table caption, or building a results table, in a report.
---

Match the M1 reports and the GRaM workshop poster. A reader who has seen one SCA figure should be able to read the next one without learning a new encoding.

The common panel types have helpers, and their docstrings explain the mechanics. This file says which helper to use, and when.

## Geometry panels

A geometry panel shows a space: a latent scatter, an embedding projection, a color cube. Draw the space itself, with little else:

- Fix the limits from the domain; never autoscale. Panels then compare across conditions, and a collapsed dimension looks collapsed.
- Hide the axes.
- Draw the bound (the sphere or cube) instead.

Helpers:

- `sca.colorcube.plot_latent_disc` draws spherical latents.
- `sca.vis.plot_rgb_cube` draws cubes. `CUBE_VIEWS` explains the choice of view, `truth=` with `align_to_cube` handles recovered cubes, and `s=` or `diameter=` sizes the marks.
- `sca.vis.draw_cube_bound` draws the bound for a panel that draws its own marks.

A hand-drawn panel follows the same conventions:

- equal aspect;
- marks and rim annotations with `clip_on=False` (see `draw_cube_bound`);
- 3D projections orthographic and top-down, so the panel is a 2D slice: `ax.view_init(elev=90, azim=-90)`, `ax.set_proj_type('ortho')`, view margin 0.

## Charts

A chart (a loss curve, a score sweep, a schedule) keeps its axes. Use the stylesheet defaults from `mini.vis`.

### Axes and scales

- Use meaningful ticks. A hue axis gets named ticks (Red, Green, Blue) instead of 0–1.
- Choose `sharex` and `sharey` by the units. Panels that measure the same quantity share a scale. Panels that measure different quantities get their own, however close the numbers. Two panels with nearly equal limits look like a bug.
- Label the roles of an equation with the symbols of $P_o(y \mid a, b)$: *a* and *b* for the operands, *y* for the answer, *o* for the op, and `?` and `=` as printed. Keep op1, op2 and ans for code and data columns. New figures follow this; older reports keep their labels.

### Sequences: smooth steps

Use a smooth step only when the x axis is position in a sequence (tokens or roles). On any other axis (training steps, layer depths or slices, conditions), join the points with straight segments or leave them as markers. A smooth step then always means a sequence.

- Draw per-token series with `mini.vis.smooth_step`: plateaus joined by S-curve risers. Its band, area and marks companions follow the same shape, and `smooth_step_marks` puts the weight on the plateaus, for a handful of discrete sites.
- The docstrings cover `ramp`, `breaks`, `elide` and `fillet`. A fillet draws straight risers with round corners of a given radius in points; use it when the slope shows a rate.
- Put a marker on each plateau of the main series, to show where the measurements were taken. The markers are the data; the curve between them is drawn for the eye. Ghosts and reference series stay plain.
- `sca.vis_probes` is the reference implementation.

### Telling series apart

- Give each series a marker shape as well as a color, in most charts. Shape keeps series apart where color can't: on paper, for a reader with color blindness, and where color is data (below). `ex-2.2.8` gives each family its own shape.
- Encode an ordinal series (depth, size) as ordered shades of one colormap, not as separate hues. Pick the stops with `light_dark`, because a colormap's dark end vanishes on a dark background.
- Draw range bands (`fill_between`) before any summary line, or give the bands a lower `zorder`.
- In a multi-panel figure, draw the other runs or conditions as hairline ghosts behind each panel's own series: thin, faint, neutral ink, under everything else. The reader can then compare a panel with its neighbors in place, and see at a glance when a panel matches the rest. References: `stack_panel` in `docs/m2/ex-2.2.21/report.py`, and the trajectory figure in `docs/m2/ex-2.1.10/report.py`.

### Which chart to draw

- **Not a heatmap**, except for a confusion matrix (below). The eye compares heights and slopes far better than shades, so use a line, smooth step or bar.
  - A quantity measured by position and slice is a stack of smooth-step traces, one per slice: `sca.vis_probes.draw_depth_stack`, or `stack_panel` above.
  - A series over the tokens of one piece of text is a subline (below).
- **Repeated over seeds: draw the seeds.** Give each condition a column with a thin bar behind it spanning the seed range, the seeds jittered and faded, and the seed mean on top in the condition's marker. A bar chart of means hides the one seed that behaved differently, and that seed is usually the interesting one. Reference: `dots` in `docs/m2/ex-2.2.9/report.py`.
- **Varies with a term weight: draw the weights too.** When we expect a quantity to change with the anchor weight $\lambda_a$ or the anti weight $\lambda_{\bar s}$ (per slice or along training), add short shared-x panels under the main one. On an epoch axis, draw the weight schedule; on a slice axis, the weight at each slice. The reader then sees the cause beside the effect. `slice-terms` and `late-pull` draw schedule strips under their epoch charts.

## Confusion matrices

A confusion matrix shows where a model puts mass it shouldn't.

- Rows are the true class (an op, a concept). Columns are where the mass goes.
- Each square counts mass on answers of the column class that the true class cannot give.
- Blank the diagonal and outline it. It holds a different quantity, on a different scale.
- Color the other squares with a sequential map that starts at the page color, so it prints: `light_dark("Blues", "magma")`.
- Print values only above a floor, so the few squares that matter stand out.

To compare conditions, draw one small matrix per condition in a grid, with shared axes and one colorbar. The reader can then follow a square across conditions.

Where a condition removes a class (a dropped op, an ablated concept):

- Hatch its row densely, since the row has no data.
- Hatch its column faintly and sparsely, over the values, which stay readable. Don't outline the column: its edges fall on the boundaries with its neighbors, so an outline is hard to follow.

That column counts mass on the answers of a class the model never learned, so it gives the background level for the other squares.

Reference: `confusion_draw` in `docs/m2/ex-2.2.18/report.py`. The pattern should also work for intervention experiments, with the intervention in place of the dropped class.

## Gates and thresholds

Where a hypothesis is scored against a gate, draw the gate in the figure. The reader then sees the verdict instead of working it out.

- a dashed rule at the gate level;
- a dotted rule for a secondary level under it (a partial-credit bar, a reference value);
- the **failing side hatched**:

```python
ax.axhspan(..., facecolor="none", edgecolor=..., hatch="//", lw=0, alpha=0.1, zorder=0)
```

Use a hatch, not a tint: a tint would compete with the color of the marks, and color is data. A miss then looks like a mark that has strayed into a region, and the reader needs no arithmetic to tell which side is which.

Two mechanics to get right:

1. `axhspan` sizes itself from the current y-limits and then counts as data for autoscaling. Draw it after the marks and restore the limits (`lo, hi = ax.get_ylim()` … `ax.set_ylim(lo, hi)`). Draw everything else first, or the frozen limits will clip it.
2. When the same gate appears in two sections, draw it the same way both times, so the reader decodes it once.

`gate_line` in `docs/m2/ex-2.2.9/report.py` does all of this.

## Legends

Put the legend on the figure, not on one axes, under `layout="constrained"`:

```python
fig.legend(handles, labels, loc="outside upper center", ncols=len(labels), frameon=False)
```

Take the handles from whichever axes has the full set. Inside an axes, a legend crowds the data and can cover a hatched gate region; above the panels, it looks like a key to the whole figure. The `fig_legend` helper in `docs/m2/ex-2.2.9/report.py` is two lines and worth copying.

Better still, need no legend. Where the marks show the encoding themselves (see *Color is data*), a legend repeats it.

## Color is data

Color each mark with the color it stands for. A legend or colorbar is almost always the wrong tool.

- Put comparisons in the mark: facecolor for the model output, edgecolor (or an inset patch, for grids) for the true input. Damage then shows as a mismatch between face and edge.
- Draw a loss-vs-hue line as segments, each colored by the color at its x, with round caps to avoid gaps.
- In prose and HTML tables, name a palette color with an inline swatch: `sca.data.colors.swatch`.

## Grading clouds

A grading figure shows how a response, measured per grid color, varies with redness. Draw it as a dithered cloud with `sca.vis_grading.GradingCloud`. A mean line or envelope hides too much of the structure, and grid vertices are too heavy. The cloud works alone or aligned with `smooth_step` overlays.

When each color has a distribution of responses (say, damage per line, grouped by the color that sets the dose of the line), pass the cloud `quantile_stack(values, color)` with `lerp=True`. Each sample takes its height from the quantile function of its color, so the height of the cloud shows the spread, and a bimodal response shows as two bands.

The dither gives a rare line almost no ink. Where single unusual lines matter, overlay them:

- per x level, a thin rule from the least to the most extreme line, capped by a dot in the color of that line;
- a mean line with a halo (`withStroke`), so it stays visible across a dense cloud.

Reference: the damage-by-dose figure in `docs/m2/ex-2.2.1/report.py`.

## Sublines

A subline prints the text itself, with one sparkline per series under it, aligned to the tokens: `subline.subline.Subline(…).plot(tokens, series)`. Its docstring has the mechanics.

Use one when the reader needs to see _which_ token a value belongs to. Per-character surprisal and predictive entropy over one prompt are the standing cases (ex-2.1.1, ex-2.1.2). A matplotlib chart of the same series loses the alignment with the glyphs, and a heatmap loses the rate of change.

- Tokens can be any width. A wide token draws as a plateau across its glyphs, as in `smooth_step`.
- The theme reads the page's variables (`--bg`, `--fg-muted`, `--font-mono`), so the report needs no styling. Put a one-off override in `vars=`, which sets custom properties on that SVG alone. Never use `css=`: it reaches every subline on the page.
- Wrap the SVG with `figure_html` and externalize the group, as for any other figure.
- Give the wrapper an `aria_label`. An inlined strip has no alt text of its own; a screen reader announces the label, and a Markdown render shows it in place of the markup. The `alt-text` skill says what to write.

## Result tables

Accompany a table with at least one chart, almost always. A table gives precision, but it takes effort to read.

### Classes and layout

Every table in a report gets the same style from `docs/report.css`, Markdown or authored HTML, so the `<table>` takes no class. Never style a table with inline `style=`: a change to the stylesheet then restyles every report.

Cells take two classes:

- `num` on numeric `<th>`s and their `<td>`s, to right-align them on tabular figures;
- `range` on a spread quoted beside a value.

Give a table a caption with a `/// caption` block, or with `figure_html(..., class_="report-figure")` for a table built in code, as for a figure.

Layout needs no class. The `mini.lit` stylesheet gives every table and figure the full width of the page, and holds the caption to the reading measure. On screen, cells don't wrap, and a table wider than the page scrolls sideways in its own box; in print, the cells wrap to fit.

Tables print like booktabs (three horizontal rules, no cell boxes), so don't draw your own rules.

In a scored table, show at a glance what counts as good:

- Mark the desired direction of each column (↑ or ↓, as in the report's glossary) in its header. Write it after the header words with a plain space; the stylesheet puts it, light, in the top-right corner of the cell.
- Bold the values that pass their gate.

### Values over several runs

Put a value over several runs in one cell with `mini.vis.spread(values)`. It writes the median, then the maximum and minimum small after it, as `0.89<sup>0.91</sup><sub>0.83</sub>` for median 0.89, max 0.91, min 0.83. The tags go inside spans with the `spread` classes from `docs/report.css`, which stack the `<sup>` over the `<sub>`, so each cell takes no more height than a plain number.

- The bounds are plain values, never offsets from the median.
- They replace a "range" column, or "0.83 to 0.91" beside the value.
- A single run in the same column goes through `spread(x)` too, so it lines up with the medians.
- The `strong=` predicate bolds any of the three numbers that cross a threshold the claim rests on, such as a maximum spill past the criterion.
- Explain the notation once per table in the caption with `spread_key()` ("Each value is median, with max over min, over the runs", drawn in the same stacked notation). `lead=` and the first argument adjust it. Don't add a sentence that describes the range.

Prose still quotes a range in words.

### Short names

Table headers run narrow, so a few names have short forms in headers and figure labels: `diff` for the op `difference` (as in the D2.2 post). Prose keeps the full names. Add a short form here before you use it, so every report shortens the same way.

## Theming

Pass every figure through `@themed` (see `mini.vis`). It renders the plot function once per theme; its docstring explains why the data is computed outside the function.

Inside, pick theme-dependent values with `light_dark(light, dark)`. That includes colormaps: the pale end of a light-only map disappears on dark, so pick the map per theme.

- diverging: `light_dark("RdBu_r", "berlin")` (`berlin` ships with matplotlib ≥3.11);
- sequential: a `LinearSegmentedColormap.from_list` running from near the background to the theme accent.

Check a dark variant by compositing `_assets/<name>-dark.png` over `#111`. Dark exports are transparent, and the Read tool's default matte hides real problems and shows false ones.

## Captions and sub-figures

Put the title in the caption, as its opening phrase. Never use `fig.suptitle`; `ax.set_title` still names a panel within a figure.

A caption helps the reader decode the figure ("Each column shows…"). It may keep one clause of interpretation where an encoding needs it. Put findings and their evidence in the prose near the figure. Tables get captions on the same terms.

In prose, a figure is Markdown: an image (a static SVG beside the script), a Markdown table, or a table built in code, followed by a `/// caption` block (see `style-md`). Use `figure_html` for a figure assembled in code that needs something Markdown can't give, such as an `aria_label` on a group of inline SVGs. `themed` and `svg_figure` build on it.

Put panels in one matplotlib figure only when they share axes, a colorbar, or a scale the reader compares across. Otherwise:

- render each panel as its own `@themed` figure with a short caption;
- wrap the group in `figure_html(body, caption=..., aria_label=...)`, with the shared decoding in the outer caption.

Each panel then keeps its own size, and the row reflows on a narrow screen. The `mini.lit` stylesheet styles the nesting, and the docstring explains `aria_label`.

Give every figure alt text (see the `alt-text` skill).

## Prior art

M1's figure code lives in [ex-preppy `src/ex_color/vis/`](https://github.com/z0u/ex-preppy/tree/main/src/ex_color/vis). [references/ex-preppy-vis.md](references/ex-preppy-vis.md) reviews it module by module.
