---
version: 1
slug: "web-browse-html"
primary_target: "web/browse.html"
related_targets: ["web/browse.css","web/browse.js"]
---

# Reference browser: surface brief

Scope: `web/browse.html` (with `browse.css` and `browse.js`) and its viewer dialog. Mode: Operate. Visual redesign only, so behaviour, data and filtering logic are unchanged. The pose checker (`web/index.html`) is out of scope and must look the same afterwards, because `style.css` is shared.

Audience and job: art students and hobbyists practising anime head construction. They use it on a desktop beside a drawing app, or on a laptop, tablet or phone beside a sketchbook. They set an angle (often a hard one) and study real drawings at that angle.

Constraints:
- Every setting lives in the left panel. From the top: head, Y/P/R readout, coverage chart, then collapsible sections: Range, Filters (including search), Sort, Dev tools (closed by default and visually quiet; includes reviews, my rating, hidden only, corrected angles, review queue link, quality run, score explanations).
- The header holds the logo slot (top-left, dashed placeholder, the user supplies the logo later) and the dark-mode toggle.
- The results area holds only a count headline, an active-settings summary, and the grid of figures.
- The head model is replaceable: the user may swap Loomis/sphere for an anime face model. The world must not depend on Loomis.
- Dark mode is optional. The first visit follows the system setting, and the toggle persists the choice.
- Fonts are bundled locally (offline portable folder). WCAG AA contrast in both themes.
- No paper texture, halftone or grain as decoration.

Open decisions: product name and logo; the fate of the dev controls; all behaviour questions (sparse-angle handling, comparing references, practice sets).

## Direction contract

THESIS: The browser is a printed study plate from a two-colour drawing manual. Every reference is a numbered figure, and the angle is a drawn construction. It refuses the dark gallery with filter rows over the art.

OWN-WORLD: Black ink and one vermilion spot on light plate paper. Pale vermilion tint blocks hold the settings rail. Full vermilion means "your angle" and nothing else. Confidence is encoded as fill: solid, hatched, dotted. Condensed gothic for figure numbers and readouts, a plain sans for UI, 1.5px ink rules, no radius. Dark mode is the reversed plate: ink ground, paper-coloured line, a lifted vermilion, and a deep vermilion-brown tint.

STORY: The learner sets an angle, sees at once how well the angle is covered in the chart of heads, scans numbered figures captioned with their angle and confidence, and opens one to study it.

FIRST VIEWPORT: Header: logo slot left, theme toggle right. Left rail (about 380px, tint block): the 3D head, Y/P/R in fixed tabular cells in vermilion, then the coverage chart directly under it (small heads per 15° cell, ink weight for count, fill for confidence, your cell circled in vermilion) with a margin note, then collapsed settings sections. Results: a "Figures 1–120 of 4,707" headline, the active-settings summary, and a five-column grid of figures with "Fig. N · Y+33 P+23" captions and a confidence swatch.

FORM: Instruction Plate, position 5 on the ordered grounded list, seed:5cdb3c1a732ecd3d. Raises: fixed-cell readouts (split-flap); vermilion reserved for your angle (wayfinding); confidence as fill (labanotation); margin notes beside what they explain (centre-rail); a drawn head in each caption as proof (monochrome).

FINISH: unreviewed and undocumented is unfinished; this build ends with the finish review, the verdict, DESIGN.md, and every shipping raster carrying its provenance
