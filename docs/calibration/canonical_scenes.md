# Canonical Showcase & Benchmark Scenes

Every benchmark, quantization A/B test, parity check, and README showcase in `tela` **must reuse these locked canonical assets, prompts, and seeds** instead of inventing one-off scenes.

All canonical inputs (ref images, guide/canvas videos, and locked `.txt` prompts) are permanently hosted in one clean folder on HuggingFace:
**[`https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/canonical`](https://huggingface.co/datasets/sfumato-ai/tela-showcase/tree/main/canonical)**

## Asset Registry

| Category & Asset | HuggingFace Download URL (`canonical/`) | RTX 3090 (`workstation`) | RTX 4090 (`workstation-4090-remote`) |
| --- | --- | --- | --- |
| **Ref · La Dama Sheet** (`3788×1904`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/refs/dama_sheet_final.png` | `/media/zuppif/Cancro/tela-assets/canonical/dama_sheet_final.png` | `~/h3-engine-data/showcase/sheets/dama_sheet_final.png` |
| **Ref · La Dama Milan Café** (`4 MP`, `1728×2368`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/refs/dama_4mp_milan_cafe.png` | — | `~/h3-engine-data/showcase/4090/dama_4mp_milan_cafe.png` |
| **Ref · Cara Portrait** (`1122×1402`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/refs/cara-face.png` | `/media/zuppif/Cancro/tela-assets/canonical/cara-face.png` | `~/h3-engine-data/showcase/sheets/cara-face.png` |
| **Guide · `2 · crush`** (`3.0 s · 73 f`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/guide-crush-3s.mp4` | `/media/zuppif/Cancro/tela-assets/canonical/guide-crush-3s.mp4` | `~/h3-engine-data/r5-opsd05-viz/guide-crush-3s.mp4` |
| **Guide · `3 · Night Car`** (`3.0 s · 73 f`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/drive-car-night-3s.mp4` | `/media/zuppif/Cancro/tela-assets/canonical/drive-car-night-3s.mp4` | `~/h3-engine-data/r5-night-car/drive-car-night-3s.mp4` |
| **Guide · La Dama Brooklyn Bridge** (`90 f` Viggle) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/dama_bridge_source_90f.mp4` | — | — |
| **Canvas · La Dama Café Base** (`1.0 MP · 56 f` Inpaint) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/dama_cafe_1mp_base.mp4` | — | — |
| **Guide · `--facefix` Clip 1** (`small_face_2_src`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/small_face_2_src.mp4` | — | — |
| **Guide · `--facefix` Clip 2** (`face_small_src`) | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/guides/face_small_src.mp4` | — | — |
| **Prompt · Scene 1 (`2 · crush`, seed `1489`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/01_dama_crush_ref2va.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/01_dama_crush_ref2va.txt` | `~/h3-engine-data/showcase/canonical/prompts/01_dama_crush_ref2va.txt` |
| **Prompt · Scene 2 (`3 · Night Car`, seed `1490`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/02_dama_night_car_ref2va.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/02_dama_night_car_ref2va.txt` | `~/h3-engine-data/showcase/canonical/prompts/02_dama_night_car_ref2va.txt` |
| **Prompt · Scene 3 (La Dama Milan Café, seed `1494`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/03_dama_milan_cafe_i2v.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/03_dama_milan_cafe_i2v.txt` | `~/h3-engine-data/showcase/canonical/prompts/03_dama_milan_cafe_i2v.txt` |
| **Prompt · Scene 4 (Cara Bed Whisper, seed `42`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/04_cara_bed_whisper_ugc.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/04_cara_bed_whisper_ugc.txt` | `~/h3-engine-data/showcase/canonical/prompts/04_cara_bed_whisper_ugc.txt` |
| **Prompt · H3-Image 1 (`ig_01_diner_cara`, seed `101`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/05_ig_01_diner_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/05_ig_01_diner_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/05_ig_01_diner_cara_h3image.txt` |
| **Prompt · H3-Image 2 (`ig_02_matcha_cafe_cara`, seed `202`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/06_ig_02_matcha_cafe_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/06_ig_02_matcha_cafe_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/06_ig_02_matcha_cafe_cara_h3image.txt` |
| **Prompt · H3-Image 3 (`ig_03_golden_hallway_cara`, seed `303`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/07_ig_03_golden_hallway_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/07_ig_03_golden_hallway_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/07_ig_03_golden_hallway_cara_h3image.txt` |
| **Prompt · H3-Image 4 (`ig_04_boutique_flash_cara`, seed `404`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/08_ig_04_boutique_flash_cara_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/08_ig_04_boutique_flash_cara_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/08_ig_04_boutique_flash_cara_h3image.txt` |
| **Prompt · H3-Image 5 (`ig_03_golden_hallway_t2i`, seed `303`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/09_ig_03_golden_hallway_t2i_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/09_ig_03_golden_hallway_t2i_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/09_ig_03_golden_hallway_t2i_h3image.txt` |
| **Prompt · H3-Image 6 (`dama_milan_cafe`, seed `1491`)** | `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/canonical/prompts/10_dama_milan_cafe_h3image.txt` | `/media/zuppif/Cancro/tela-assets/canonical/prompts/10_dama_milan_cafe_h3image.txt` | `~/h3-engine-data/showcase/canonical/prompts/10_dama_milan_cafe_h3image.txt` |

## Task → Locked Scene Routing (Mandatory)

| Task | Mandatory Canonical Scene | Seed |
|---|---|---:|
| **Ref2VA (Close Selfie Lip-Sync)** | Scene 1 · `2 · crush` (`dama_sheet_final.png` + `guide-crush-3s.mp4`) | `1489` |
| **Ref2VA (Night Low-Light Motion)** | Scene 2 · `3 · Night Car` (`dama_sheet_final.png` + `drive-car-night-3s.mp4`) | `1490` |
| **I2V + Audio / Long Video (`--window-blend`)** | Scene 3 · La Dama Milan Café (`dama_4mp_milan_cafe.png` + `la_dama_1mp`) | `1494` |
| **Photorealistic UGC Speech / Quant Parity** | Scene 4 · Cara Bed Whisper *"You know... I do not exist."* (`cara-face.png`) | `42` |
| **H3-Image Ref2I (`16.82 MP` · `3552×4736`)** | `ig_01_diner_cara`, `ig_02_matcha_cafe_cara`, `ig_03_golden_hallway_cara`, `ig_04_boutique_flash_cara` (`cara-face.png:640x768`) or `dama_milan_cafe` (`dama_sheet_final.png:640x768`) | `101` / `202` / `303` / `404` / `1491` |
| **H3-Image Pure T2I (`16.82 MP` · `3552×4736`)** | `ig_03_golden_hallway_t2i` (no `--ref`) | `303` |
| **Viggle Remake** | La Dama Brooklyn Bridge (`dama_bridge_source_90f.mp4`) or official Viggle clips | `1489` |
| **Inpainting & `--facefix`** | La Dama Ermine→Kitten (`dama_cafe_1mp_base.mp4`) or `small_face_2` / `face_small` | `42` |

---

## Scene 1: `2 · crush` — La Dama Close Selfie Lip-Sync (Ref2VA)

- **Refs:** `dama_sheet_final.png:0.92mp`, `guide-crush-3s.mp4`
- **Size / Frames / Audio / Seed:** `--size 0.92mp --frames 73 --audio forced --seed 1489`
- **Standard Pika LoRA & Knots:** `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 --spark on --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`

```text
subject_definitions:
<Subject 1> is the young Renaissance Italian noblewoman of the character sheet <Picture 1>: her face, pale porcelain skin, hazel-brown eyes, sleek dark chestnut hair parted sharply in the center and tucked behind her ears, thin black horizontal headband across her forehead, long strand of glossy black beads around her neck, deep crimson velvet square-necked bodice with dark brown embroidered trim, fitted slate-blue silk and crimson-gold brocade Renaissance sleeves, and dark charcoal pleated wool skirt.
<Subject 2> is the performer in <Video 1>: her body motion, head turns, expression timing, mouth movement, lip-sync, gaze, position and scale in the frame.
<Subject 3> is the scene of <Video 1>: a bright room with a plain white wall, a close selfie.
<Video 1> is the source video for the target video edit. The performer's face and hair in it are hidden under a heavy blur with landmark dots. The blur and dots only carry her head motion and expression; they are not part of any picture, and they never appear in the target video.

summary:
[video editing + audio reuse] The target video is an edited version of <Video 1>. <Subject 1> from <Picture 1> replaces the performer in <Video 1>, wearing her exact crimson velvet square-necked bodice, slate-blue silk Renaissance sleeves, long black beaded necklace, and thin black forehead headband from <Picture 1>, performing every movement and expression of <Subject 2> in <Subject 3>, with the original sound. The blur and landmark dots on <Video 1> never appear in the target video.

retention_analysis:
<Video 1> (shot length and original sound): partially_preserved - the shot length and the original sound remain; the original performer, her clothes, the blur, and dots are not kept.
<Subject 2> (throughout [Shot 1]): motion_preserved - her head movement, expression timing, mouth movement, lip-sync, gaze, position and scale remain.
<Subject 3> (throughout [Shot 1]): fully_preserved - the same bright room, plain white wall, soft daylight and camera path as <Video 1>.
<Subject 1> (throughout [Shot 1]): fully_preserved - her exact face, sleek dark center-parted hair, thin black forehead headband, black beaded necklace, crimson velvet bodice, and slate-blue silk sleeves come cleanly from <Picture 1>.

detailed_description:
Realistic phone footage in a bright room in soft daylight, filmed as a selfie at arm's length; her hands stay out of view. [Shot 1] <Subject 1> from <Picture 1> replaces the performer in <Video 1> and performs every motion and expression of <Subject 2>, frame by frame, in <Subject 3>: a bright room with a plain white wall behind her. She is framed close from straight ahead, from the top of her head to her chest; the view shows her face, her neck, her shoulders and upper bodice. She wears her exact deep crimson velvet square-necked Renaissance bodice with dark brown trim, slate-blue silk upper sleeves, long glossy black beaded necklace around her neck, and thin black horizontal headband across her forehead from <Picture 1>. Her sleek dark chestnut brown hair is parted sharply in the center and tucked neatly behind her ears. She keeps her front to the camera and never turns. (at 0.0 s) Her lips are pushed into a pout, her eyes on the lens. (at 0.5 s) She holds the pout. (at 1.0 s) She holds the pout, her brows lowering. (at 1.5 s) <Subject 1> (S1) sings along, <d>[English] you've</d>, the pout ending in a frown. (at 2.0 s) (S1) sings along, <d>[English] got a crush</d>, her mouth open. (at 2.5 s) Her mouth stays open, her eyes half closing. She lip-syncs the vocals in the original sound of <Video 1>, whether she speaks or sings; the soundtrack itself is unchanged. The camera starts very close to her face, pulls back by 0.5 s, then stays close with a small handheld drift and roll, matching the framing and speed of <Video 1> throughout. Her face is sharp, natural and fully visible in every frame, lit by the same soft daylight as the room, with real skin texture. The picture is clean, with no blur or dots anywhere. One continuous shot with no cuts.

overall_soundscape:
The original sound of <Video 1>: a pop song with a woman's singing voice.

non_diegetic_music:
N/A
```

---

## Scene 2: `3 · Night Car` — La Dama Back Seat at Night (Ref2VA)

- **Refs:** `dama_sheet_final.png:0.92mp`, `drive-car-night-3s.mp4`
- **Size / Frames / Audio / Seed:** `--size 0.92mp --frames 73 --audio forced --seed 1490`
- **Standard Pika LoRA & Knots:** `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0 --spark on --knots 1.0,0.972973,0.923077,0.8,0.571429,0.333333,0.0`

```text
subject_definitions:
<Subject 1> is the young woman of the character sheet <Picture 1>: only her face, identity, hair, and thin black forehead headband. She is a young Renaissance Italian noblewoman with fair porcelain skin, hazel-brown eyes, sleek dark chestnut brown hair parted sharply in the center and tucked behind her ears, wearing a thin black horizontal headband straight across her forehead.
<Subject 2> is the woman in <Video 1>: her body, her clothes and jewellery, her body motion, head turns, hand gestures, expression timing, mouth movement, gaze, position and scale in the frame.
<Subject 3> is the scene of <Video 1>: the back seat of a moving car at night with the window open, close handheld framing.
<Video 1> is the source video for the target video edit. The woman's face and hair in it are hidden under a heavy blur with landmark dots. The blur only carries her head motion and expression; it is not part of any picture, and it never appears in the target video.

summary:
[video editing + audio reuse] The target video is an edited version of <Video 1>. <Subject 2> gets the face and hair and thin black forehead headband of <Subject 1> and keeps everything else, in <Subject 3>, with the original sound. She stays dressed exactly as in <Video 1> in every frame; the blur on <Video 1> is not part of the target video.

retention_analysis:
<Video 1> (shot length and original sound): partially_preserved - the shot length and the sound remain; the woman's face and hair and the blur are not kept.
<Subject 2> (throughout [Shot 1]): partially_preserved - her body, clothes, movement, gestures, expression timing, mouth movement, gaze, position and scale remain; only her face and hair are replaced by those of <Subject 1>.
<Subject 3> (throughout [Shot 1]): fully_preserved - the same car interior, night light, city skyline, overpass and camera path as <Video 1>.
<Subject 1> (throughout [Shot 1]): attribute_transfer - her exact face and hair come from <Picture 1>, not from <Video 1>; her face's skin tone blends naturally with the dim night car lighting and the neck and arms of <Subject 2>, never the colour of the blur.

detailed_description:
Realistic phone footage in the back seat of a moving car at night, filmed by another person holding the phone; she holds nothing. [Shot 1] <Subject 2>, with the face and hair and thin black forehead headband of <Subject 1>, performs her own motion and expressions as shown in <Video 1>, frame by frame, in <Subject 3>: the back seat of a car with the open side window behind her, a lit city skyline across dark water outside, then a concrete overpass with street lamps, and the grey roof lining above. She is framed close from the seat beside her, from the top of her head to her waist, so her head, shoulders, arms and chest show. She wears a black top with thin shoulder straps and a low neckline. Her hair is sleek dark chestnut brown parted in the center and tucked behind her ears, with a thin black horizontal headband across her forehead. She keeps her chest toward the camera the whole time and never turns her body; only her head turns. At the start her head is turned toward the picture left while the night breeze moves her hair, then she faces the lens. She turns her head toward the window at the picture right. She lifts one hand and touches her hair near the top of her head, her eyes half closed. Still lifting her hand, she turns her face up toward the picture right. She lowers her hand and tips her head back with her chin up and her eyes closed. Her head rolls toward the window at the picture right, her face turned up. She keeps her head back for a few seconds, swaying gently with the music. As the car passes under the overpass she turns her face up toward the picture left in profile, lit from the side by the passing lamps. She lowers her head and looks ahead past the camera. At the end she turns her face to the lens and looks straight into the camera, her lips closed. She lip-syncs the vocals in the original sound of <Video 1>, whether she speaks or sings; the soundtrack itself is unchanged. The camera is handheld close to her with a small drift and moves with the car, matching the framing and speed of <Video 1> throughout. Her face is sharp, natural and fully visible in every frame, lit by the same dim city light and passing street lamps as the car at night, with real skin texture. The picture is clean, with no blur or dots anywhere. One continuous shot with no cuts.

overall_soundscape:
The original sound of <Video 1>: music with a steady beat.

non_diegetic_music:
N/A
```

---

## Scene 3: La Dama Milan Café (I2V)

- **Ref:** `dama_4mp_milan_cafe.png:736x1024`
- **Size / Frames / Audio / Seed:** `--width 736 --height 1024 --frames 73 --audio generate --seed 1494`

```text
subject_definitions:
<Subject 1>: The exact young Renaissance Italian noblewoman seated at the sunlit Milanese Carrara marble café table from <Picture 1>, wearing her deep crimson velvet bodice with slate-blue silk sleeves, black beaded necklace, and thin black forehead headband, holding a white porcelain espresso cup with a small white ermine perched beside her on the marble tabletop.

summary:
[image-to-video + audio generation] Living 3-second handheld smartphone video continuing seamlessly from <Picture 1> at the sunlit Milanese sidewalk café during golden hour, with natural ambient café audio.

retention_analysis:
<Picture 1> (scene, subject identity, Renaissance dress, espresso cup, white ermine, Milanese arcade): fully_preserved across all frames.

detailed_description:
[Shot 1] Natural handheld 24mm smartphone video continuing seamlessly from <Picture 1> at the sunlit Milanese Carrara marble sidewalk café table during golden hour. <Subject 1> slowly lifts her small white porcelain espresso cup toward her lips, takes a gentle delicate sip, then lowers the cup slightly toward its saucer with a calm serene half-smile toward the lens while blinking naturally. Beside her on the marble tabletop, the alert small white ermine turns its head curiously toward the espresso cup, twitches its tiny ears and whiskers, and shifts its front paws softly. Warm late-afternoon golden sunlight shimmers gently across the marble table, the velvet fabric, and the historic travertine Milanese arcade behind her as soft-focus passersby stroll past in the background. Subtle authentic handheld camera micro-movement, crisp skin pores, realistic lighting continuity, one continuous shot with no cuts.

overall_soundscape:
Warm natural Milanese sidewalk café ambience: soft clink of a white porcelain espresso cup on its saucer, quiet distant Italian conversation and footsteps across cobblestones, gentle late-afternoon breeze.

non_diegetic_music:
N/A
```

---

## Scene 4: Cara Bed Whisper — *"You know... I do not exist."* (Photorealistic UGC Speech & Quant Parity)

- **Ref:** `cara-face.png` (`1122×1402`, `--ref-tokens full`)
- **Size / Frames / Audio / Seed:** `--size 736x1312 --frames 73 --audio generate --seed 42` *(or `--frames 97` / `107 f` for the full 4.5 s whisper)*
- **LoRAs:** `--lora pika_h3_flex_ref2va_v1_bf16.safetensors:1.0:branch --lora MMH3-RealismSlider-V1.safetensors:1.0:branch` *(or `minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors:1.0` + `MMH3-RealismSlider-V1.safetensors:1.0` for 8-step turbo; or `MMH3-RealismSlider-V1.safetensors:1.0` alone with `--steps 25 --shift 6/3` for 25-step base)*
- **Optional Slightly-Cool iPhone Neutral Curve (`7200K` Apple Neutral, `-c:a copy`):**
  `colortemperature=temperature=7200,selectivecolor=reds='0 -0.05 -0.14 0':yellows='0 0 -0.24 0',curves=m='0/0.035 0.15/0.175 0.5/0.52 0.85/0.865 1/0.985',eq=saturation=0.95`

```text
subject_definitions:
<Subject 1>: The young woman from <Picture 1>, keeping her exact face, eyes, eyebrows, nose, lips, skin tone, and dark brown hair.

summary:
[reference generation] Casual handheld vertical front-facing iPhone video of <Subject 1> lying on an unmade bed in a normal apartment bedroom, leaning close to the phone camera to whisper.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, natural skin, and hair fully_preserved from <Picture 1>.

detailed_description:
[Shot 1] Live-action, casual unedited vertical front-facing iPhone selfie video. <Subject 1> (S1), wearing a plain dark grey cotton t-shirt, lies on her stomach propped on her elbows on an unmade white bed in a slightly cluttered ordinary bedroom lit by flat overcast daylight from a window off to the side. The front camera has deep focus so the plain wall, nightstand, and messy sheets remain clearly visible, with slight natural handheld shake and matte, low-contrast phone exposure. She looks straight into the lens with a relaxed, neutral expression, then shifts slightly forward on the bed so her face comes close to the phone. (S1), speaking in a quiet, natural, breathy whisper close to the phone mic says: <d>[English] You know... I do not exist.</d> She stays still for a brief moment looking calmly at the camera.

overall_soundscape: Quiet apartment room tone, soft rustle of bedsheets, natural breath before speaking, close phone-mic voice proximity.

non_diegetic_music: N/A
```

---

## H3-Image Canonical Scenes (`README Section 4`, `3552×4736` · 16.82 MP)

Every `MiniMax-H3-Image` health check, regression check, quantization parity eval, and showcase render **must use these exact verbatim README Section 4 prompts, refs, resolutions, and seeds** — never invent ad-hoc still prompts or lower-resolution substitutes.

- **Shared Flags (`16.82 MP` · 6-step PDD):** `--checkpoint minimax-h3-image-int4.safetensors --quant dit=w4a8 --lora none --image-vae auto --spark on --size 3552x4736 --frames 1 --audio none` *(auto-selects 6-step PDD schedule `1.0,0.9675236940383911,0.8875485062599182,0.75,0.5327739119529724,0.23200887441635132,0.0`, `euler`, `cfg=1.0`, and `ostris_h3_image_vae_fp16.safetensors`)*
- **Published README W4A8 Reference PNGs:** `https://huggingface.co/datasets/sfumato-ai/tela-showcase/resolve/main/stills/<scene>_h3image_w4a8_16mp.png`

### H3-Image 1: `ig_01_diner_cara` — Retro Diner (Cara Ref)

- **Ref:** `--ref cara-face.png:640x768`
- **Size / Frames / Seed:** `--size 3552x4736 --frames 1 --seed 101`
- **Prompt File:** `canonical/prompts/05_ig_01_diner_cara_h3image.txt`
- **Published README Still:** `stills/ig_01_diner_cara_h3image_w4a8_16mp.png`

```text
Candid vertical 24mm f/1.8 smartphone photograph taken across a white laminate booth table inside a brightly lit California retro burger diner at night. Overhead rectangular recessed fluorescent ceiling fixtures and warm spot lights illuminate the white walls, red glazed ceramic wall tiles, red-and-white striped vinyl booth backrests, and a planter box filled with dark green faux ivy and red roses behind the booth. Seated centered in the red vinyl booth is the woman from <Picture 1>, wearing minimal small gold hoop earrings, a delicate fine gold pendant necklace, and a ribbed heather-grey fitted tank top. She leans slightly forward with her head tilted candidly, holding a half-unwrapped cheeseburger in white printed paper with one hand while her other hand rests casually on her shoulder, looking straight into the phone lens. On the white table in front of her sit a bright red plastic diner tray holding a wrapped burger and napkins, a paper boat of golden French fries topped with melted cheddar and caramelized onions, and two tall white-and-red palm-tree-patterned paper soda cups with clear lids and straws. Authentic smartphone optical depth of field with crisp background clarity, soft fill lighting, casual Instagram story color grading.
```

### H3-Image 2: `ig_02_matcha_cafe_cara` — Matcha Café (Cara Ref)

- **Ref:** `--ref cara-face.png:640x768`
- **Size / Frames / Seed:** `--size 3552x4736 --frames 1 --seed 202`
- **Prompt File:** `canonical/prompts/06_ig_02_matcha_cafe_cara_h3image.txt`
- **Published README Still:** `stills/ig_02_matcha_cafe_cara_h3image_w4a8_16mp.png`

```text
Candid full-body vertical 24mm f/1.8 smartphone photograph shot from slightly above eye level inside a minimalist contemporary Los Angeles specialty coffee and matcha bar during bright overcast daylight. Behind the subject stretches a sculpted organic cream plaster counter wrapping around a gleaming brushed stainless-steel espresso bar lined with neatly stacked black-and-white striped paper cups, commercial matte-black espresso grinders, pour-over kettles, glass carafes, and large reflective brushed-metal wall panels softly mirroring the warm daylight from tall front windows. Standing relaxed against the curved cream counter on polished raw concrete floors is the woman from <Picture 1>, wearing tiny gold earrings, a breezy espresso-brown silk-cotton camisole top with delicate eyelet lace trim, crisp white cotton shorts, and flat white-and-brown embroidered slide sandals. In her right hand she holds a clear iced matcha latte cup with a black straw; in her left hand she carries a structured burgundy leather top-handle tote bag. Natural diffused architectural daylight from the glass storefront to the right illuminates the scene evenly with subtle soft shadows across the concrete floor, crisp smartphone clarity from foreground concrete to the stainless steel wall, candid Instagram lifestyle composition.
```

### H3-Image 3: `ig_03_golden_hallway_cara` — Golden Hallway (Cara Ref)

- **Ref:** `--ref cara-face.png:640x768`
- **Size / Frames / Seed:** `--size 3552x4736 --frames 1 --seed 303`
- **Prompt File:** `canonical/prompts/07_ig_03_golden_hallway_cara_h3image.txt`
- **Published README Still:** `stills/ig_03_golden_hallway_cara_h3image_w4a8_16mp.png`

```text
Candid close-up vertical 24mm f/1.8 smartphone flash photograph taken inside a glamorous dimly lit Bel Air evening event tent hallway draped floor-to-ceiling in sheer ivory fabric curtains glowing rich warm amber from floor-mounted tungsten uplights and glass pillar candles lining the carpeted corridor. A pale blush floral wall arrangement of hydrangeas and lilies sits beside the white entrance column on the left. Standing close to the camera in three-quarter profile with her face turned directly toward the lens is the woman from <Picture 1>, wearing small gold hoop earrings, deep crimson manicured nails, and a fitted long-sleeve black sequined sheer lace evening dress with subtle sparkle catching the camera flash. She raises one hand gracefully flat just beneath her chin in a playful pose. Direct on-camera point-and-shoot flash illuminates her and the glittering black lace sharply while throwing a crisp close shadow on the ivory wall to the left, contrasting dramatically against the glowing golden-orange backlit drapery receding into soft perspective behind her. Smartphone flash roll-off, rich warm-vs-flash color contrast, candid Instagram night-out story aesthetic.
```

### H3-Image 4: `ig_04_boutique_flash_cara` — Boutique Flash (Cara Ref)

- **Ref:** `--ref cara-face.png:640x768`
- **Size / Frames / Seed:** `--size 3552x4736 --frames 1 --seed 404`
- **Prompt File:** `canonical/prompts/08_ig_04_boutique_flash_cara_h3image.txt`
- **Published README Still:** `stills/ig_04_boutique_flash_cara_h3image_w4a8_16mp.png`

```text
Candid medium-shot vertical 24mm f/1.8 direct-flash smartphone photograph inside a modern minimalist luxury fashion boutique fitting area. Behind the subject is a sleek brushed-steel wall-mounted clothing rack with warm-white recessed linear LED strip lights underneath the upper shelf, holding neatly spaced neutral beige cashmere sweaters, cream linen shirts, and washed denim jeans on wooden hangers against matte white plaster walls. Leaning casually with her head tilted and one hand tucked into her pocket is the woman from <Picture 1>, wearing tiny gold hoop earrings and an unzipped matte-black cropped puffer jacket with a high structured collar over a fitted black ribbed knit top and faded charcoal-grey washed denim shorts with silver hardware. Direct on-camera smartphone flash illuminates her and the brushed metal rack evenly, creating crisp flash shadows behind her silhouette on the white wall and neutral garments. Smartphone wide-angle perspective, candid LA shopping Instagram story color grading.
```

### H3-Image 5: `ig_03_golden_hallway_t2i` — Golden Hallway (Pure T2I, No Ref)

- **Ref:** None (Pure T2I)
- **Size / Frames / Seed:** `--size 3552x4736 --frames 1 --seed 303`
- **Prompt File:** `canonical/prompts/09_ig_03_golden_hallway_t2i_h3image.txt`
- **Published README Still:** `stills/ig_03_golden_hallway_t2i_h3image_w4a8_16mp.png`

```text
Candid close-up vertical 24mm f/1.8 smartphone flash photograph taken inside a glamorous dimly lit Bel Air evening event tent hallway draped floor-to-ceiling in sheer ivory fabric curtains glowing rich warm amber from floor-mounted tungsten uplights and glass pillar candles lining the carpeted corridor. A pale blush floral wall arrangement of hydrangeas and lilies sits beside the white entrance column on the left. Standing close to the camera in three-quarter profile with her face turned directly toward the lens is a striking young woman in her early twenties with smooth warm-toned skin, long dark brunette waves cascading over her shoulders, small gold hoop earrings, deep crimson manicured nails, wearing a fitted long-sleeve black sequined sheer lace evening dress with subtle sparkle catching the camera flash. She raises one hand gracefully flat just beneath her chin in an effortless playful pose, lips slightly glossy and parted, eyes sharp and luminous. Direct on-camera point-and-shoot flash illuminates her face, skin texture, stray hair strands, and glittering black lace sharply while throwing a crisp close shadow on the ivory wall to the left, contrasting dramatically against the glowing golden-orange backlit drapery receding into soft perspective behind her. Authentic 35mm-like smartphone flash roll-off, rich warm-vs-flash color contrast, realistic fine grain, unedited candid Instagram night-out story aesthetic.
```

### H3-Image 6: `dama_milan_cafe` — La Dama Milan Café Still (`16.82 MP` / `4 MP` I2V Seed Frame)

- **Ref:** `--ref dama_sheet_final.png:640x768`
- **Size / Frames / Seed:** `--size 3552x4736 --frames 1 --seed 1491` *(or `1728×2368` for `Ref2VA --frames 1` 4 MP)*
- **Prompt File:** `canonical/prompts/10_dama_milan_cafe_h3image.txt`
- **Published README Still:** `stills/dama_milan_cafe_h3image_w4a8_16mp.png`

```text
subject_definitions:
<Subject 1>: The young Renaissance Italian noblewoman from <Picture 1>, keeping her exact face, pale porcelain skin, hazel-brown eyes, calm expression, sleek dark chestnut hair parted sharply in the center and tucked behind her ears, thin black horizontal headband across her forehead, long strand of glossy black beads around her neck, deep crimson velvet square-necked bodice with dark brown trim, and fitted slate-blue silk and crimson-gold brocade Renaissance sleeves.

summary:
[reference generation] Candid 24mm f/1.8 smartphone photograph of <Subject 1> seated at a sunlit Milanese Carrara marble sidewalk café table during golden hour with a small white ermine beside her.

retention_analysis:
<Subject 1> (throughout [Shot 1]): face, identity, dark center-parted hair, thin black forehead headband, black beaded necklace, crimson velvet bodice, and slate-blue Renaissance sleeves fully_preserved from <Picture 1>.

detailed_description:
[Shot 1] Candid vertical 24mm f/1.8 smartphone photograph of <Subject 1> seated at a small round weathered Carrara marble sidewalk café table in Milan during warm late-afternoon golden hour. She wears her exact crimson velvet square-necked bodice with slate-blue silk and brocade Renaissance sleeves, long black beaded necklace, and thin black horizontal forehead headband from <Picture 1>. She holds a small white porcelain Italian espresso cup with rich crema delicately in one hand while a calm, alert small white ermine with sleek white fur and a black-tipped tail sits perched gracefully beside her on the marble tabletop next to a porcelain saucer. Behind her rises a sunlit historic Milanese travertine stone arcade with warm golden reflections, wrought-iron bistro chairs, and softly blurred passersby across the cobblestone piazza. Warm directional golden-hour sunlight illuminates her cheek, velvet fabric pile, and the ermine's fine fur. Natural handheld smartphone optical depth of field, authentic natural skin pores and subtle eye catchlights, true-to-life candid color grading, zero studio polish, zero CGI look.
```
