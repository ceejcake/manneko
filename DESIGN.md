---
name: Head Angle References
description: A two-colour instruction plate for studying anime heads by angle. Black ink, one vermilion spot, and every reference a numbered figure.
colors:
  plate-paper: "#EDEDEA"
  paper-raised: "#F8F8F6"
  plate-ink: "#1B1B1B"
  ink-secondary: "#53514C"
  ink-rule: "#8A8780"
  vermilion-spot: "#CF3A1F"
  vermilion-tint: "#F3D8CE"
  tint-ink: "#5C392F"
  art-ground: "#D9D9D5"
  stage-ground: "#CBCBC6"
  scrim: "rgb(27 27 27 / .55)"
  dark-plate-paper: "#151413"
  dark-paper-raised: "#1E1C1A"
  dark-plate-ink: "#ECE9E1"
  dark-ink-secondary: "#B3AEA4"
  dark-ink-rule: "#6A665F"
  dark-vermilion-spot: "#FF6A4A"
  dark-vermilion-tint: "#2C1914"
  dark-tint-ink: "#D2B8AE"
  dark-art-ground: "#262422"
  dark-stage-ground: "#0E0D0C"
  dark-scrim: "rgb(0 0 0 / .7)"
typography:
  display:
    fontFamily: "Archivo Narrow, Arial Narrow, sans-serif"
    fontSize: "34px"
    fontWeight: 700
    lineHeight: 1.1
    letterSpacing: "-0.005em"
    fontFeature: "tnum"
  headline:
    fontFamily: "Archivo Narrow, Arial Narrow, sans-serif"
    fontSize: "19px"
    fontWeight: 700
    lineHeight: 1.15
  title:
    fontFamily: "Archivo Narrow, Arial Narrow, sans-serif"
    fontSize: "15px"
    fontWeight: 700
    lineHeight: 1
  body:
    fontFamily: "Libre Franklin, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 400
    lineHeight: 1.45
  label:
    fontFamily: "Archivo Narrow, Arial Narrow, sans-serif"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1
    fontFeature: "tnum"
  ui:
    fontFamily: "Libre Franklin, system-ui, sans-serif"
    fontSize: "13.5px"
    fontWeight: 600
  note:
    fontFamily: "Libre Franklin, system-ui, sans-serif"
    fontSize: "12.5px"
    fontWeight: 400
    lineHeight: 1.5
rounded:
  none: "0px"
spacing:
  hair: "4px"
  tight: "6px"
  sm: "8px"
  md: "10px"
  lg: "14px"
  section: "18px"
  gutter: "20px"
  results: "24px"
  figure-row: "28px"
components:
  button:
    backgroundColor: "{colors.plate-paper}"
    textColor: "{colors.plate-ink}"
    typography: "{typography.ui}"
    rounded: "{rounded.none}"
    padding: "0 14px"
    height: "36px"
  button-hover:
    backgroundColor: "{colors.plate-ink}"
    textColor: "{colors.plate-paper}"
  button-primary:
    backgroundColor: "{colors.plate-ink}"
    textColor: "{colors.plate-paper}"
    typography: "{typography.ui}"
    rounded: "{rounded.none}"
    padding: "0 14px"
    height: "36px"
  button-primary-hover:
    backgroundColor: "{colors.plate-paper}"
    textColor: "{colors.plate-ink}"
  button-quiet:
    textColor: "{colors.plate-ink}"
    padding: "2px 0"
  button-dev:
    textColor: "{colors.ink-secondary}"
    rounded: "{rounded.none}"
    padding: "0 10px"
    height: "28px"
  input-field:
    backgroundColor: "{colors.paper-raised}"
    textColor: "{colors.plate-ink}"
    typography: "{typography.body}"
    rounded: "{rounded.none}"
    padding: "0 10px"
    height: "36px"
  readout-cell:
    backgroundColor: "{colors.plate-paper}"
    textColor: "{colors.vermilion-spot}"
    padding: "8px 10px 10px"
  settings-rail:
    backgroundColor: "{colors.vermilion-tint}"
    textColor: "{colors.plate-ink}"
    width: "320px"
  figure-thumb:
    backgroundColor: "{colors.art-ground}"
    rounded: "{rounded.none}"
  viewer-tool:
    backgroundColor: "{colors.plate-paper}"
    textColor: "{colors.plate-ink}"
    rounded: "{rounded.none}"
    padding: "0 10px"
    height: "32px"
---

# Design System: Head Angle References

## Overview

**Creative North Star: "The Instruction Plate"**

The Reference browser is a printed study plate from a two-colour drawing manual. Black ink and a single vermilion spot sit on neutral plate paper. Every reference is a numbered figure with a caption, and the angle is shown as a drawn construction head, not only as numbers. The artwork carries all the colour on the page; the interface around it is ink, rules and paper.

Density is that of a manual page: compact type, tabular numerals, firm 1.5px rules dividing panels, and no ornament that does not carry information. Where a pattern appears (hatching, dotting), it is an encoding. Dark mode is the reversed plate: an ink ground, paper-coloured line, a lifted vermilion and a deep vermilion-brown tint. The system refuses the dark gallery with filter chips floating over the art.

The system is recorded from the shipped Reference browser (`web/browse.html`, `web/browse.css`, `web/browse.js`).

**Key Characteristics:**
- Two inks only: plate ink and one vermilion spot, with a pale vermilion tint for the settings rail.
- Vermilion means "your angle" and nothing else (plus the keyboard focus ring).
- Confidence is encoded by fill: solid, hatched, dotted. Never by colour.
- 1.5px ink rules, square corners everywhere, no shadows.
- Condensed gothic for figures, readouts and headings; a plain sans for UI.
- References are captioned figures: "Fig. N" and the artist on the first line, then the angle as a point, (yaw°, pitch°, roll°) with no plus signs, with Δ and the face size.

## Colors

A two-colour print palette: near-black ink and one vermilion on warm-neutral paper, reversed for dark mode.

### Primary
- **Plate Vermilion** (light `vermilion-spot`, dark `dark-vermilion-spot`): the learner's angle. Used for the Y/P/R readout numerals, the pose slider thumbs, the construction lines on the 3D head that say where it faces (centre line, eye line, brow, ticks, nose), and the coverage chart's ring and dashed tolerance box on the learner's cell. Also the 2px keyboard focus outline.

### Secondary
- **Vermilion Tint** (light `vermilion-tint`, dark `dark-vermilion-tint`): a pale screen of the spot that fills the settings rail and the narrow-screen settings sheet. It is a ground, not a signal.
- **Tint Ink** (light `tint-ink`, dark `dark-tint-ink`): secondary text set on the tint (notes, field labels, the Dev tools heading), where plain secondary ink would lose contrast.

### Neutral
- **Plate Paper** (`plate-paper` / `dark-plate-paper`): the page, button faces, chart and head-view grounds.
- **Raised Paper** (`paper-raised` / `dark-paper-raised`): input and select faces, the empty-state panel, the 3D head shell and eyes.
- **Plate Ink** (`plate-ink` / `dark-plate-ink`): text, every rule and border, solid confidence fill, primary button face.
- **Secondary Ink** (`ink-secondary` / `dark-ink-secondary`): secondary text on paper (summaries, bylines, chart axis labels).
- **Rule Grey** (`ink-rule` / `dark-ink-rule`): hairline marks only. Chart axes, empty-cell dots, the dashed logo slot, the dev divider, head grid lines. Never text.
- **Art Ground** (`art-ground` / `dark-art-ground`): behind thumbnails while they load.
- **Stage Ground** (`stage-ground` / `dark-stage-ground`): behind the image in the viewer.
- **Scrim** (`scrim` / `dark-scrim`): the viewer dialog backdrop.

### Named Rules
**The Your-Angle Rule.** Full vermilion marks the learner's chosen angle and nothing else: readouts, pose slider thumbs, the head's facing lines, the chart's circle and tolerance box on the learner's cell. Tolerance slider thumbs, primary buttons, selected states and confidence marks are ink. The single exception is the focus outline.

**The Off-the-Art Rule.** Vermilion never sits over artwork. Marks on thumbnails ("Mirrored", landmark counts) are ink on paper with a 1px ink border.

**The Ink Delta Rule.** The distance from your angle (Δ) is a fact about the figure, not your angle, so it is set in ink (bold ink in the viewer, secondary ink on cards), never vermilion.

## Typography

**Display / Label Font:** Archivo Narrow (with Arial Narrow, sans-serif), weights 400–700, bundled as WOFF2 in `web/fonts`.
**Body / UI Font:** Libre Franklin (with system-ui, sans-serif), variable 100–900, bundled as WOFF2 in `web/fonts`.

**Character:** a condensed gothic for figure numbers, readouts and plate headings, like the captions of a technical manual, against a sober grotesque for controls and prose. Both are bundled locally so the portable folder renders the same offline.

### Hierarchy
- **Display** (Archivo Narrow 700, 34px, 1.1, tabular): the result count headline ("Figures 1–120 of 4,707") and the Y/P/R readout numerals (34px/1.05, in vermilion). Drops to 26px and 24px on narrow screens. The viewer's angle readout uses 28px.
- **Headline** (Archivo Narrow 700, 19px, 1.15): the coverage chart title and the collapsible section summaries (Range, Filters, Sort). Brand title 21px/1; empty-state heading 22px.
- **Title** (Archivo Narrow 700, 15px, 1): "Fig. N" on figure captions; the tolerance outputs use 600 15px.
- **Body** (Libre Franklin 400, 14px, 1.45): base text, inputs and selects. Empty-state prose capped at 62ch.
- **Label** (Archivo Narrow 600, 13px, tabular): readout cell labels and the Y/P/R caption values; thumbnail marks at 12px.
- **UI** (Libre Franklin 600, 13.5px): button text; 13px for the theme toggle and narrow-screen "All settings", 12.5px for viewer tools.
- **Note** (Libre Franklin 400, 12.5px, 1.5): margin notes beside what they explain (head hint, chart legend, coverage count).

### Named Rules
**The Tabular Figures Rule.** Every number that changes as the learner moves (readouts, counts, captions, tolerances, Δ, pixel sizes) uses tabular numerals so columns do not jitter.

**The Sentence-Case Rule.** Labels and headings are sentence case at natural tracking. The condensed face supplies the plate voice; no uppercase tracking.

## Layout

A two-panel plate with no masthead. A full-height 320px rail on the left (tint ground, 1.5px ink rule on its right) and the results area filling the rest; each scrolls on its own.

The rail runs top to bottom: the brand (a 132px dashed logo slot holding the product name, reserved for the owner's logo), the 3D head (16:10, in a ruled paper box with the head-style select in its corner), the three Y/P/R readout cells, the coverage chart with its legend and margin note, then collapsible sections Filters (including search) and Dev tools. Rail padding is 20px; sections are separated by full-width ink rules with 10px summary padding and 18px under an open section.

The results side opens with a tab row, its pages chosen by the address hash (`tabs.js`): References, FAQ and Bugs & suggestions, in Archivo Narrow 700 19px (17px on phones, where the theme toggle keeps only its icon), the current one ink with a 4px ink bar on the row's rule, the others secondary ink; the theme toggle ends the row. The row is 50px and sticky. The rail is the same on every page. Under References, a header row: the count headline and a one-line active-settings summary on the left; on the right a toolbar of square ruled controls, 34px tall: Range, Sort and Practice dropdowns (each a button with a drawn chevron opening a 320px tint panel, ruled in ink, anchored to the button's right edge), and the images-per-row control (− n +). The row is ruled off below and sticks under the tabs. Then the figure grid: auto-fill columns of at least 150px (six at 1440px, five at 1280px) until the visitor presses − or +, which fixes the count (remembered in `refBrowserCols`; double-clicking the number returns to auto-fill). 26px row gap and 16px column gap, results padding 24px 32px 40px. Below 140px a tile drops the artist, the swatch and the face size, keeping "Fig. N" and the angle; below 100px the caption goes entirely.

The Filters search box takes tags as well as text (`tag-search.js`). Typing opens a list in place under the box, ruled like the Expressions list. Each row has a name, a muted kind for artists, characters and series, and the number of faces with it in parentheses at the right. Picking a row (click, or Enter on the highlighted one) adds an ink chip under the box, and the grid keeps faces that have every chip. A chip's × removes it, and so does Backspace in an empty box. In the viewer, the artist, character and series names are underlined buttons; "Show all tags" lists the picture's Haruka tags as small ruled boxes. Clicking any of them adds its chip and closes the viewer.

The spacing rhythm is small and stepped (4, 6, 8, 10, 14, 18, 20, 24, 28px). Gaps inside a caption or control are 6–8px; between blocks in the rail, 14–18px.

**Narrow screens (≤900px):** the page scrolls as one column. A 56px brand row (the logo slot shrunk to the name) scrolls away; under it the rail becomes a sticky top strip: a 92px square head beside the readout cells and an "All settings" button. The chart, Filters and Dev tools move into a bottom sheet (tint ground, ink rule on top, up to 78vh) that "All settings" opens; while open, the button is inked. The results toolbar wraps to its own rows under the headline, and its panels span the full width. The grid defaults to two columns (22px by 12px gaps). In the viewer, the stage stacks above the info panel.

## Elevation & Depth

None. The system is flat: no box shadows anywhere. Depth and grouping come from 1.5px ink rules, the tint ground of the rail against the paper of the results, and the scrim behind the viewer dialog. The 3D head is rendered with unlit flat fills so it reads as a drawing, not a shaded volume.

### Named Rules
**The Printed-Flat Rule.** Nothing floats. Separate with a rule or a change of ground, never a shadow or blur.

## Shapes

Square corners throughout (0px radius): buttons, inputs, selects, cells, thumbnails, the chart, the viewer dialog. Borders are 1.5px solid ink (`--rule`), reduced to 1px only for thumbnail marks and dev-only controls. Dashed lines mean a placeholder or a lesser tier: the dashed logo slot and the dashed divider above the viewer's dev controls. Slider thumbs are 11px squares on a 1.5px hairline track. Section disclosure marks are a drawn plus and minus in rule weight, not glyphs. Circles belong to the construction head: the mini heads, the chart heads and the learner's ring.

## Components

### Buttons
Printed and plain: a ruled box that inverts on hover.
- **Shape:** square (0px), 1.5px ink border, 36px tall, 14px side padding, Libre Franklin 600 13.5px.
- **Default:** paper face, ink text. **Hover:** ink face, paper text (0.15s colour transition).
- **Primary:** ink face, paper text; hover reverses to paper. Primary is ink, not vermilion.
- **Quiet:** borderless underlined text (1px underline, 2px on hover), for secondary actions in a row.
- **Disabled:** 45% opacity, no hover change.
- **Pressed toggles** (presets, quality options, band table): ink face with paper text via `aria-pressed`.
- **Theme toggle:** a ruled 34px button with a sun or moon icon, labelled as the action it performs: "Dark mode" in the light theme, "Light mode" in the dark theme.

### Inputs / Fields
- **Style:** 36px, raised-paper face, 1.5px ink border, 0px radius, 14px body text. Selects draw their own chevron from two gradient strokes. Placeholder in secondary ink.
- **Focus:** the global 2px vermilion outline at 3px offset.
- **Checkboxes:** 16px, native, ink accent colour.
- **Sliders:** a 1.5px ink hairline with an 11px square thumb. Pose sliders use a vermilion thumb; tolerance sliders use an ink thumb. Disabled tolerance rows drop to 45% opacity.

### Readout Cells (signature)
Three fixed cells (Yaw, Pitch, Roll) in a ruled 3-column box on paper, divided by ink rules. Each holds a condensed 600 13px label in secondary ink, an editable number in vermilion Archivo Narrow 700 34px tabular, and its pose slider. Numbers are signed with a true minus and a degree mark.

### Figure Card (signature)
A borderless button holding a square ruled thumbnail on the art ground and a caption plate beneath. The caption reads "Fig. N" (title type), then a 20px mini construction head (circle, centre line for yaw, brow line for pitch, rotated by roll, with a filled nose dot while the face points toward the viewer), then the Y/P/R values (label type), with the confidence swatch pushed to the right. A byline row below holds the artist and, at right, Δ from your angle and the face size in px, in secondary ink. Hovering scales the image 3.5% with a 0.5s ease-out; mirrored images are flipped and marked "Mirrored".

### Confidence Fill (encoding)
Confidence is shown by fill inside a 13px ruled square, and by the fill of the chart heads: **solid ink = high, hatched (45° lines) = medium, dotted = low.** These are data encodings with a legend, never texture or decoration, and they are always ink.

### Coverage Chart (signature)
A 2:1 ruled canvas on paper titled "Where the drawings are". It draws one small construction head per 15° cell of yaw × pitch, turned to that cell's angle. Head size encodes how many drawings the cell holds (log scale); head fill encodes the cell's usual confidence by the fill rule above. Empty cells are a single rule-grey dot. Thin rule-grey axes cross at 0°; axis labels in secondary ink. The learner's angle is a 2px vermilion ring with a dashed vermilion box showing the tolerance. Clicking or dragging on the chart sets the angle. (The direction contract asked for ink weight to show count; the build uses head size instead, a recorded adaptation.)

### Construction Head (3D)
The 3D query head takes a palette by role, so the same colouring applies to any head model, including a future anime face model that replaces the Loomis head and sphere. Roles: grid and side guides in rule grey; outline, jaw and features in ink; side planes in secondary ink; the facing lines (centre, eye line, brow, ticks, facing) and the nose in vermilion; shell and eyes in raised paper (85% shell opacity light, 75% dark); unlit flat fills; scene ground plate paper. A replacement model should map its own parts to these roles rather than introduce new colours.

### Collapsible Sections
Native disclosure rows: a full-width ink rule above, headline type, and a drawn plus (closed) or minus (open) at the right. Range holds the presets as small 28px buttons; Filters holds the search field; Sort follows.

### Dev Tools (quieter tier)
Dev-only controls are a step below the learner's. In the rail, the Dev tools section uses a UI-weight 14px summary in tint ink instead of headline type, at 13px. In the viewer, dev controls sit under a 1px dashed rule-grey divider, as 28px buttons with a 1px rule-grey border, secondary-ink text and transparent face, hovering to a secondary-ink fill.

### Brand and theme toggle
There is no masthead. The brand heads the rail: a 132px-tall dashed rule-grey frame, a placeholder reserved for the owner's logo, with the product name (the page's h1) centred in Archivo Narrow 700 30px. The theme toggle ends the tab row. Light is the default on first visit, whatever the system colour scheme; the toggle saves the choice in `localStorage` (`refBrowserTheme`); `?theme=light|dark` overrides both for previews. The theme is applied before first paint.

### FAQ page
A reading page inside the same shell. A 34px "Questions" headline with a note line, ruled off; then a 210px sticky question index (grouped, a 1.5px ink rule on its left, the question in view marked by a 4px ink bar and 600 weight) beside a 68ch column of answers. Groups are headed in 15px condensed secondary ink over an ink rule; each question is Archivo Narrow 700 21px with 15px/1.6 body under it, divided by 1px rule-grey hairlines. Confidence is explained with the real swatches. A quiet "Show me" button with a drawn left arrow outlines the rail part the answer is about (3px ink outline that closes in from 14px, 1.8s); on phones it opens the settings sheet first. `#faq-<id>` links straight to a question.

### Bugs & suggestions board
The third tab (`board.js`; `#board`, `#board-<n>` for one post). It has the same 34px headline and note as the FAQ, with a primary "New post" button on the right. Under it is a row of controls:
- a search field;
- a segmented All / Bugs / Suggestions / Other choice (ruled boxes that share their rules, the chosen one ink);
- Status and Order (Top, Newest, Latest activity) selects.

Posts are a ruled list, 84ch wide.
- **Each post** leads with its votes: a 46px ruled column holding an up arrow, the score (upvotes minus downvotes) in Archivo Narrow 700 19px, and a down arrow. The arrow you pressed fills with ink, and that ink fill means it is yours; pressing it again takes the vote back. Beside the votes are the title (Archivo Narrow 700 20px), a two-line excerpt, and a meta line.
- **Meta line:** flair (Bug, Suggestion or Other) in condensed caps; status as a small ruled caps box (Planned outlined, Fixed ink-filled, Duplicate / Won't do / Hidden dashed in rule grey); number, author and age.
- **The maker** shows as a small ink-filled "Maker" tag in place of a name.

New post opens a ruled panel on raised paper. As the title is typed, an "Already posted?" list, with a 4px ink rule on its left, shows the most similar posts with their own vote columns. One post's page shows:
- a bigger vote column beside the title (56px wide, score 25px);
- the body, with the visitor's own line breaks;
- comments divided by hairlines, then the comment form;
- for the maker, a dashed-ruled Maker panel.

There is no colour anywhere on the board beyond ink and paper. When the maker is signed in, a dashed-ruled "Face reports" panel follows the list. It has one row per reported face: the 72px crop, the key and count, the reasons as ruled caps boxes, the angle shown, and notes set off by a rule-grey bar. A "Done" button ends each row.

The viewer's actions end with a quiet "Report" link (`report.js`). It opens a small ruled form on raised paper under the actions: three reasons as radio buttons, an optional note, and "Send report". After sending, the form is replaced by a bold thank-you line.

### Viewer Dialog
A ruled paper dialog (up to 1120px) over the scrim. Left, a grab-to-pan stage on the stage ground with 32px ruled square tool buttons at bottom right. Right, a 330px info panel: a 40px mini head beside the Y/P/R readout in 28px condensed ink, the Δ line, artist and metadata, the confidence swatch, then actions with the primary button full width.

## Do's and Don'ts

### Do:
- **Do** reserve vermilion for your angle (readouts, pose thumbs, the head's facing lines, the chart ring and tolerance box) and the focus outline.
- **Do** separate panels with 1.5px ink rules and keep every corner square (0px).
- **Do** encode confidence by fill (solid high, hatched medium, dotted low) and show the legend wherever the fill appears.
- **Do** caption every reference as a figure: "Fig. N" and Y/P/R in tabular condensed type. The mini head with its nose dot appears in the viewer, not in the dense grid captions.
- **Do** set Δ and all other figure facts in ink.
- **Do** put margin notes in note type next to the thing they explain.
- **Do** give any replacement head model the same palette roles (ink construction, rule-grey guides, vermilion facing lines, raised-paper shell, flat fills).
- **Do** label the theme toggle with the action it performs, and keep dev-only controls a visible step quieter than the learner's actions.
- **Do** keep text on the tint in tint ink, and keep rule grey for marks only.

### Don't:
- **Don't** put vermilion over artwork, on primary buttons, on selected states or on confidence marks.
- **Don't** use colour to encode confidence or quality.
- **Don't** add shadows, blurs, gradients or rounded corners.
- **Don't** add paper texture, grain or halftone as decoration; hatching and dotting are reserved for the confidence encoding.
- **Don't** set text in rule grey.
- **Don't** float filter chips or controls over the artwork; settings live in the rail (or the narrow-screen sheet).
