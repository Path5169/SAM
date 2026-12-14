"""
SAM Image Intelligence — Expanded 50-Prompt Evaluation Suite

Comprehensive benchmark spanning 13 challenging categories:
1. Photorealistic Scenes
2. Portraits & Human Subjects
3. Architecture & Interiors
4. Nature & Landscapes
5. Science Fiction & Space Exploration
6. Complex Spatial Compositions & Count Adherence
7. Objects, Robotics & Machinery
8. Lighting & Atmosphere (Chiaroscuro, Volumetric, Neon)
9. Detailed Micro-Textures & Material Shaders
10. Challenging Perspective & Focal Depth (Macro, Telephoto, Wide)
11. Text Rendering & Signage Stress Tests
12. Negation & Forbidden Element Adherence
13. Fine Geometric Structures & Contrast
"""

BENCHMARK_PROMPTS_50 = [
    # -------------------------------------------------------------
    # Category 1: Photorealistic Scenes (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "photo_01",
        "category": "Photorealism",
        "prompt": "hyperrealistic documentary photography of an elderly craftsman carving an intricate wooden clock in an authentic Swiss alpine workshop, natural daylight through dust motes, 50mm f/1.8 lens",
        "negative_prompt": "blurry, illustration, render, smooth plastic, CGI, oversaturated, deformed",
        "focus": "Documentary realism, natural skin pores, realistic wood shavings, authentic atmospheric dust",
        "expected_elements": ["elderly craftsman", "wooden clock", "alpine workshop", "natural daylight"],
    },
    {
        "id": "photo_02",
        "category": "Photorealism",
        "prompt": "candid street photograph of a bustling Tokyo ramen bar counter at night, steaming bowls of tonkotsu ramen, chef plating noodles, reflective wet wooden bar, shallow depth of field",
        "negative_prompt": "painting, drawing, anime, blurry, distorted faces, unrealistic steam",
        "focus": "Steam physics, realistic food presentation, ambient warm lantern lighting",
        "expected_elements": ["ramen bar", "steaming noodles", "chef", "wooden counter"],
    },
    {
        "id": "photo_03",
        "category": "Photorealism",
        "prompt": "national geographic photograph of an arctic fox curled on a windswept snow dune, sharp icy whiskers, wind-blown fur texture, cold overcast blue-hour lighting",
        "negative_prompt": "cartoon, low resolution, flat textures, mutated paws, digital art",
        "focus": "Sub-surface fur scattering, individual whiskers, windblown snow crust",
        "expected_elements": ["arctic fox", "snow dune", "fur texture", "cold lighting"],
    },
    {
        "id": "photo_04",
        "category": "Photorealism",
        "prompt": "high-end editorial fashion portrait taken on 35mm film, model wearing a heavy wool trench coat in rainy London square, wet asphalt reflections, soft umbrella fill flash",
        "negative_prompt": "airbrushed, plastic skin, doll face, 3d render, extra limbs",
        "focus": "Film grain fidelity, wet textile behavior, natural eye catchlights",
        "expected_elements": ["model", "wool trench coat", "wet asphalt", "London square"],
    },

    # -------------------------------------------------------------
    # Category 2: Portraits & Human Subjects (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "portrait_01",
        "category": "Portraits & Anatomy",
        "prompt": "intimate portrait of a retired naval captain, weathered facial wrinkles, gray beard, piercing blue eyes, wool turtleneck, warm Rembrandt studio lighting, 85mm lens",
        "negative_prompt": "smooth skin, deformed eyes, extra fingers, cartoon, distorted anatomy",
        "focus": "Facial symmetry, natural wrinkles, eye pupil realism, Rembrandt triangle lighting",
        "expected_elements": ["naval captain", "weathered wrinkles", "blue eyes", "Rembrandt lighting"],
    },
    {
        "id": "portrait_02",
        "category": "Portraits & Anatomy",
        "prompt": "close-up portrait of a young female ceramicist laughing, hands holding wet terracotta clay, splattered denim apron, sunlight through studio skylight, natural freckles",
        "negative_prompt": "mutated hands, missing fingers, extra digits, plastic skin, distorted smile",
        "focus": "Hand anatomy, distinct fingers, clay texture on skin, natural laughing expression",
        "expected_elements": ["ceramicist", "hands holding clay", "freckles", "studio skylight"],
    },
    {
        "id": "portrait_03",
        "category": "Portraits & Anatomy",
        "prompt": "cinematic side profile of an African marathon runner after a race, sweat beads glinting on dark skin, focused breathing expression, golden hour rim light, bokeh stadium track",
        "negative_prompt": "cloned faces, flat skin, blurry, anatomical distortion, artifacts",
        "focus": "Sweat droplets on skin, profile facial proportions, dramatic edge lighting",
        "expected_elements": ["marathon runner", "sweat beads", "golden hour rim light", "stadium"],
    },
    {
        "id": "portrait_04",
        "category": "Portraits & Anatomy",
        "prompt": "environmental portrait of an aerospace engineer wearing safety glasses inspecting an avionics circuit board with tweezers, focused gaze, LED ring light reflection",
        "negative_prompt": "deformed hands, crossed eyes, fused fingers, surreal, blurry",
        "focus": "Hand precision, glass refraction through safety spectacles, intricate PCB context",
        "expected_elements": ["engineer", "safety glasses", "tweezers", "circuit board"],
    },

    # -------------------------------------------------------------
    # Category 3: Architecture & Interiors (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "arch_01",
        "category": "Architecture & Interiors",
        "prompt": "architectural photograph of a minimalist brutalist concrete living room, floor-to-ceiling glass wall looking onto a tranquil pine forest, polished screed floor with sunlight casting sharp geometric shadows",
        "negative_prompt": "cluttered, crooked lines, blurry, low resolution, warped perspective",
        "focus": "Parallel vertical perspective, concrete board-formed texture, crisp shadow edges",
        "expected_elements": ["concrete living room", "glass wall", "pine forest", "sharp geometric shadows"],
    },
    {
        "id": "arch_02",
        "category": "Architecture & Interiors",
        "prompt": "interior wide shot of a grand Gothic cathedral nave, soaring ribbed stone vaulting, colorful light beams streaming through stained glass rose window, symmetrical perspective",
        "negative_prompt": "asymmetrical, warped pillars, blurry, cartoon, flat lighting",
        "focus": "Architectural symmetry, volumetric stained glass illumination, stone groin vaults",
        "expected_elements": ["cathedral nave", "ribbed vaulting", "stained glass", "volumetric light beams"],
    },
    {
        "id": "arch_03",
        "category": "Architecture & Interiors",
        "prompt": "contemporary Japanese teahouse pavilion made of raw cedar timber and shoji paper screens, surrounded by a raked gravel zen rock garden, overcast diffuse sky",
        "negative_prompt": "modern skyscraper, neon, cluttered, chaotic, low quality",
        "focus": "Raked gravel line consistency, timber joinery, diffused shoji translucency",
        "expected_elements": ["teahouse pavilion", "cedar timber", "shoji screens", "raked zen garden"],
    },
    {
        "id": "arch_04",
        "category": "Architecture & Interiors",
        "prompt": "Scandinavian modern kitchen interior, matte black cabinetry, waterfall marble island with subtle gray veining, brushed brass pendant lights, morning light",
        "negative_prompt": "dirty, messy, warped countertops, cartoon, low quality",
        "focus": "Kitchen island rectilinear geometry, marble veining, brushed metal reflections",
        "expected_elements": ["matte black cabinetry", "marble island", "brass pendant lights", "clean surfaces"],
    },

    # -------------------------------------------------------------
    # Category 4: Nature & Landscapes (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "nature_01",
        "category": "Nature & Landscapes",
        "prompt": "wide-angle landscape photograph of Patagonia granite peaks reflected in a mirror-still turquoise glacial lake at sunrise, vibrant alpine glow on jagged cliffs, crisp foreground boulders",
        "negative_prompt": "blurry, muddy water, oversaturated neon, smog, low resolution",
        "focus": "Water reflection fidelity, mountain silhouette, morning alpine light gradient",
        "expected_elements": ["granite peaks", "turquoise glacial lake", "sunrise alpine glow", "foreground boulders"],
    },
    {
        "id": "nature_02",
        "category": "Nature & Landscapes",
        "prompt": "drone view looking down onto the dramatic coastline of the Faroe Islands, emerald green clifftops plunging into stormy churning dark ocean, white sea foam crests",
        "negative_prompt": "tropical beach, palm trees, calm water, cartoon, flat textures",
        "focus": "Wave foam fluid dynamics, vertical cliff scale, atmospheric coastal mist",
        "expected_elements": ["emerald clifftops", "churning ocean", "sea foam", "Faroe coastline"],
    },
    {
        "id": "nature_03",
        "category": "Nature & Landscapes",
        "prompt": "dense temperate rainforest in the Pacific Northwest, moss-draped ancient redwood trunks, lush sword ferns on forest floor, morning sunbeams breaking through canopy fog",
        "negative_prompt": "dry desert, dead trees, barren, cartoon, oversaturated",
        "focus": "Foliage density, bark texture, god rays filtering through forest canopy",
        "expected_elements": ["redwood trunks", "moss", "sword ferns", "sunbeams in fog"],
    },
    {
        "id": "nature_04",
        "category": "Nature & Landscapes",
        "prompt": "vast Namib desert red sand dunes under clear deep cobalt sky, knife-edge dune ridge casting pitch black shadow on one slope and brilliant orange on the other slope",
        "negative_prompt": "vegetation, water, clouds, footprints, blurry ridge",
        "focus": "Sharp dune crest separation, shadow contrast, sand ripple micro-textures",
        "expected_elements": ["red sand dunes", "knife-edge ridge", "sharp shadow transition", "cobalt sky"],
    },

    # -------------------------------------------------------------
    # Category 5: Science Fiction & Space Exploration (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "scifi_01",
        "category": "Sci-Fi & Space",
        "prompt": "detailed photograph of a heavy robotic exploration rover on the rust-red surface of Mars, articulated sensor mast, textured tank treads kicking up fine red dust, distant jagged caldera",
        "negative_prompt": "cartoon, alien monsters, flying cars, low quality, smooth plastic",
        "focus": "Mechanical articulation, authentic NASA rover aesthetic, realistic Martian dust",
        "expected_elements": ["robotic rover", "Mars surface", "sensor mast", "tank treads", "red dust"],
    },
    {
        "id": "scifi_02",
        "category": "Sci-Fi & Space",
        "prompt": "interior of an orbital space station observation dome, panoramic glass panels framing the illuminated arc of Earth with aurora borealis ribbons shimmering below",
        "negative_prompt": "fantasy, flat earth, cloudy windows, cartoon, low resolution",
        "focus": "Curved window frame geometry, aurora luminescence, realistic Earth curvature",
        "expected_elements": ["space station interior", "panoramic glass", "Earth curvature", "aurora borealis"],
    },
    {
        "id": "scifi_03",
        "category": "Sci-Fi & Space",
        "prompt": "astronaut in a bulky white extravehicular pressurized suit floating in open space during a repair mission, solar panels of spacecraft reflected in gold helmet visor, starfield background",
        "negative_prompt": "deformed hands, suit tears, cartoon, anime, blurry visor",
        "focus": "Gold visor specular reflection, pressurized fabric wrinkling, tether physics",
        "expected_elements": ["astronaut", "white spacesuit", "gold visor reflection", "starfield"],
    },
    {
        "id": "scifi_04",
        "category": "Sci-Fi & Space",
        "prompt": "futuristic modular lunar research outpost nestled at the rim of Shackleton crater, solar array towers tracking low sun, reflective thermal blanket foil, lunar regolith",
        "negative_prompt": "green grass, blue sky, trees, cartoon, unrealistic fire",
        "focus": "Crinkled insulation foil realism, harsh lunar shadows without atmosphere, vacuum contrast",
        "expected_elements": ["lunar outpost", "Shackleton crater rim", "solar arrays", "thermal foil"],
    },

    # -------------------------------------------------------------
    # Category 6: Spatial Compositions & Count Adherence (5 prompts)
    # -------------------------------------------------------------
    {
        "id": "spatial_01",
        "category": "Spatial & Counts",
        "prompt": "studio product shot of exactly three ceramic coffee mugs in a neat horizontal row on a slate surface: a matte yellow mug on the left, a matte blue mug in the center, and a matte red mug on the right",
        "negative_prompt": "four mugs, two mugs, one mug, glossy, dirty, overlapping, messy",
        "focus": "Strict 3-object count adherence, left-to-right color alignment, spatial spacing",
        "expected_elements": ["exactly three mugs", "yellow on left", "blue in center", "red on right"],
    },
    {
        "id": "spatial_02",
        "category": "Spatial & Counts",
        "prompt": "clean still life showing a glossy green glass sphere positioned strictly to the left of a polished white marble cube on an ebony wood tabletop, soft diffuse studio lighting",
        "negative_prompt": "sphere on right, cube on left, touching, fused objects, blurry",
        "focus": "Relative spatial positioning (sphere left of cube), material contrast",
        "expected_elements": ["green glass sphere", "left position", "white marble cube", "right position"],
    },
    {
        "id": "spatial_03",
        "category": "Spatial & Counts",
        "prompt": "top-down flat lay arrangement of five distinct vintage brass keys organized vertically in parallel on aged dark parchment, even shadow beneath each key",
        "negative_prompt": "four keys, six keys, random pile, overlapping, modern keys",
        "focus": "Discrete object count (5 keys), parallel orientation, individual shadows",
        "expected_elements": ["five brass keys", "parallel vertical arrangement", "dark parchment"],
    },
    {
        "id": "spatial_04",
        "category": "Spatial & Counts",
        "prompt": "a tall frosted glass vase holding exactly two long-stemmed white calla lilies, set on a round side table in front of an empty cream wall, minimalist composition",
        "negative_prompt": "many lilies, three flowers, bouquet, colorful, cluttered",
        "focus": "Exact 2-flower count, isolated minimalist subject, delicate petal curvature",
        "expected_elements": ["frosted glass vase", "exactly two calla lilies", "cream wall background"],
    },
    {
        "id": "spatial_05",
        "category": "Spatial & Counts",
        "prompt": "a wooden artist desk with an open sketchbook in the foreground center, a ceramic jar of paintbrushes to the upper right, and a brass desk lamp to the upper left illuminating the page",
        "negative_prompt": "disorganized, misplaced objects, cartoon, flat, blurry",
        "focus": "Triangular 3-point spatial composition (foreground center, upper left, upper right)",
        "expected_elements": ["sketchbook center", "paintbrush jar upper right", "brass lamp upper left"],
    },

    # -------------------------------------------------------------
    # Category 7: Objects, Robotics & Machinery (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "machinery_01",
        "category": "Robotics & Machinery",
        "prompt": "macro photograph of an open Swiss mechanical tourbillon watch movement, exposed gear train with ruby jewel bearings, blued steel screws, circular Geneva stripes finishing",
        "negative_prompt": "digital watch, blurry gears, fused cogs, melted metal, low quality",
        "focus": "Gear teeth separation, ruby jewel translucency, polished beveling",
        "expected_elements": ["tourbillon movement", "gear train", "ruby bearings", "Geneva stripes"],
    },
    {
        "id": "machinery_02",
        "category": "Robotics & Machinery",
        "prompt": "industrial hydraulic robot arm precision-welding a car chassis, bright blue electric welding sparks, orange glowing weld seam, textured cast iron arm body",
        "negative_prompt": "cartoon, sci-fi laser, blurry, static sparks, plastic arm",
        "focus": "Welding spark motion blur, high dynamic range illumination, metallic chassis",
        "expected_elements": ["hydraulic robot arm", "car chassis", "blue welding sparks", "orange weld seam"],
    },
    {
        "id": "machinery_03",
        "category": "Robotics & Machinery",
        "prompt": "vintage 1960s rangefinder camera with black textured leatherette body and brushed chrome top plate, 35mm f/2 lens with clear glass elements, resting on dark walnut wood",
        "negative_prompt": "modern DSLR, plastic body, blurry lens, scratched, distorted dials",
        "focus": "Knurled dial grips, glass element anti-reflective coating, chrome sheen",
        "expected_elements": ["rangefinder camera", "chrome top plate", "leatherette body", "glass lens"],
    },
    {
        "id": "machinery_04",
        "category": "Robotics & Machinery",
        "prompt": "aviation turbofan jet engine core mounted on test stand, intricate titanium compressor blades, fuel injector manifolds, clean industrial testing facility",
        "negative_prompt": "exploded, melted blades, cartoon, toy engine, low resolution",
        "focus": "Titanium blade curvature and radial repetition, industrial cleanliness",
        "expected_elements": ["turbofan engine", "titanium blades", "fuel manifold", "test facility"],
    },

    # -------------------------------------------------------------
    # Category 8: Lighting & Atmosphere (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "lighting_01",
        "category": "Lighting & Atmosphere",
        "prompt": "dramatic chiaroscuro still life in the style of Caravaggio, a single candle illuminating a cut pomegranate with glistening ruby seeds, deep pitch black background",
        "negative_prompt": "brightly lit, flat light, cartoon, low contrast, washed out",
        "focus": "Extreme dynamic range, single-point candlelight falloff, seed translucency",
        "expected_elements": ["single candle", "cut pomegranate", "ruby seeds", "chiaroscuro shadow"],
    },
    {
        "id": "lighting_02",
        "category": "Lighting & Atmosphere",
        "prompt": "cyberpunk alleyway in heavy rain at midnight, neon signs in magenta and cyan casting dual-tone specular reflections onto wet asphalt and puddle ripples",
        "negative_prompt": "daylight, dry street, sunny, flat colors, low resolution",
        "focus": "Dual-color rim lighting, puddle reflection physics, water ripple distortion",
        "expected_elements": ["rainy alleyway", "magenta neon", "cyan neon", "wet asphalt reflections"],
    },
    {
        "id": "lighting_03",
        "category": "Lighting & Atmosphere",
        "prompt": "underwater cavern photograph with bioluminescent jellyfish emitting soft ethereal blue-green glow, illuminating textured limestone stalactites, suspended plankton particles",
        "negative_prompt": "sunlight, dry cave, cartoon, flat colors, oversaturated",
        "focus": "Bioluminescent volumetric glow, water scattering, limestone textures",
        "expected_elements": ["underwater cavern", "bioluminescent jellyfish", "blue-green glow", "stalactites"],
    },
    {
        "id": "lighting_04",
        "category": "Lighting & Atmosphere",
        "prompt": "golden hour backlit silhouette of an oak tree on a rolling grassy hill, warm amber lens flare spreading across the frame, long stretching shadows across vibrant green grass",
        "negative_prompt": "no shadows, overcast, dark, washed out, cold light",
        "focus": "Optical lens flare realism, long directional shadow perspective, sunset warmth",
        "expected_elements": ["oak tree silhouette", "golden hour backlighting", "lens flare", "long shadows"],
    },

    # -------------------------------------------------------------
    # Category 9: Detailed Micro-Textures & Materials (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "texture_01",
        "category": "Textures & Materials",
        "prompt": "extreme macro photograph of genuine weathered dark saddle leather, showing microscopic organic pore structure, natural cross-hatch creasing, and heavy waxed thread stitching",
        "negative_prompt": "smooth plastic, faux leather, blurry, low resolution, digital render",
        "focus": "Pore structure fidelity, fibrous waxed thread, natural material imperfection",
        "expected_elements": ["weathered leather", "pore structure", "creasing", "waxed stitching"],
    },
    {
        "id": "texture_02",
        "category": "Textures & Materials",
        "prompt": "close-up of raw fractured black obsidian rock, razor-sharp conchoidal fracture edges, highly reflective glassy surfaces catching a thin strip of white studio light",
        "negative_prompt": "matte stone, gray granite, soft edges, blurry, cartoon",
        "focus": "Conchoidal fracture geometry, specular reflection sharpness, pitch-black mineral depth",
        "expected_elements": ["black obsidian", "conchoidal fractures", "razor edges", "specular highlight"],
    },
    {
        "id": "texture_03",
        "category": "Textures & Materials",
        "prompt": "microscopic view of intricate dendritic ice frost crystals spreading across a cold glass pane, delicate feather-like hexagonal branching structures, dark blue twilight behind",
        "negative_prompt": "flat ice cube, water splashes, blurry, cartoon, low resolution",
        "focus": "Dendritic crystal branching, razor-thin sharp focus, glass clarity",
        "expected_elements": ["ice frost crystals", "dendritic branching", "glass pane", "twilight background"],
    },
    {
        "id": "texture_04",
        "category": "Textures & Materials",
        "prompt": "macro texture of brushed aerospace grade titanium plate, microscopic linear machining striations, subtle rainbow oxidation anodizing colors, countersunk hex bolt",
        "negative_prompt": "smooth aluminum, painted metal, rusty, blurry, dirty",
        "focus": "Anisotropic brushed reflection, micro-striation continuity, precise hex socket",
        "expected_elements": ["brushed titanium", "machining striations", "anodized colors", "hex bolt"],
    },

    # -------------------------------------------------------------
    # Category 10: Challenging Perspectives & Focal Depth (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "perspective_01",
        "category": "Perspective & Focal Depth",
        "prompt": "extreme macro 2:1 photograph of a honeybee eye and head covered in golden pollen grains, single water droplet on antenna, razor-thin depth of field with creamy bokeh background",
        "negative_prompt": "blurry insect, cartoon, dead bee, fused anatomy, low magnification",
        "focus": "Compound eye ommatidia pattern, individual pollen grains, droplet refraction",
        "expected_elements": ["honeybee head", "pollen grains", "water droplet", "shallow depth of field"],
    },
    {
        "id": "perspective_02",
        "category": "Perspective & Focal Depth",
        "prompt": "dramatic worm's-eye view looking directly straight up at three modern glass skyscrapers converging toward the sky, clouds moving rapidly through center opening",
        "negative_prompt": "ground view, flat horizon, crooked, low buildings, blurry",
        "focus": "Extreme 3-point vertical convergence, architectural glass reflections, verticality",
        "expected_elements": ["worm's-eye perspective", "three skyscrapers", "vertical convergence", "sky opening"],
    },
    {
        "id": "perspective_03",
        "category": "Perspective & Focal Depth",
        "prompt": "bird's-eye straight-down satellite photograph of an agricultural pivot irrigation circle pattern in sandy desert, circular green crops contrasting with pale yellow desert terrain",
        "negative_prompt": "angled view, mountains, blurry, low resolution, horizon visible",
        "focus": "Nadir 90-degree orthogonal perspective, geometric circular symmetry, terrain contrast",
        "expected_elements": ["straight-down bird's-eye view", "circular crop fields", "desert contrast"],
    },
    {
        "id": "perspective_04",
        "category": "Perspective & Focal Depth",
        "prompt": "telephoto compression shot of layered mountain ridges at sunset, aerial haze creating subtle atmospheric perspective steps from dark foreground ridges to pale lavender distant peaks",
        "negative_prompt": "wide angle, flat landscape, no depth, blurry, cartoon",
        "focus": "Telephoto depth compression, tonal atmospheric steps, layered planar separation",
        "expected_elements": ["telephoto compression", "layered mountain ridges", "atmospheric perspective", "sunset"],
    },

    # -------------------------------------------------------------
    # Category 11: Text Rendering & Signage Stress Tests (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "text_01",
        "category": "Text & Signage",
        "prompt": "rustic wooden coffee shop chalkboard sign with clean handwritten chalk lettering that reads 'COFFEE', placed on an outdoor brick sidewalk with a potted fern next to it",
        "negative_prompt": "gibberish text, unreadable lettering, digital font, blurry sign",
        "focus": "Chalk typography fidelity, text legibility benchmark, wooden frame texture",
        "expected_elements": ["chalkboard sign", "legible text 'COFFEE'", "brick sidewalk", "potted fern"],
    },
    {
        "id": "text_02",
        "category": "Text & Signage",
        "prompt": "glowing red neon sign on a dark brick wall spelling the word 'OPEN', bright tube glow casting red light onto mortar joints, authentic electrical transformer wiring",
        "negative_prompt": "unreadable letters, misspelled, cartoon, day time, white sign",
        "focus": "Neon letter coherence ('OPEN'), glowing tube glass, mortar reflections",
        "expected_elements": ["red neon sign", "word 'OPEN'", "brick wall", "red glow"],
    },
    {
        "id": "text_03",
        "category": "Text & Signage",
        "prompt": "close-up of a vintage brass office door nameplate with deeply engraved crisp capital letters reading 'SAM', mounted on polished dark oak wood",
        "negative_prompt": "crooked letters, blurry engraving, misspelled text, plastic plate",
        "focus": "Engraved typography legibility ('SAM'), brass chamfered edges, wood grain",
        "expected_elements": ["brass nameplate", "crisp letters 'SAM'", "polished oak door"],
    },
    {
        "id": "text_04",
        "category": "Text & Signage",
        "prompt": "a clean modern paperback book cover lying flat on a table with bold black serif title reading 'AI', clean white paper cover with minimalist geometric emblem below",
        "negative_prompt": "garbled text, unreadable symbols, cluttered, blurry",
        "focus": "Character shape consistency, bold serif letterforms, cover layout",
        "expected_elements": ["book cover", "bold title 'AI'", "white paper", "minimalist emblem"],
    },

    # -------------------------------------------------------------
    # Category 12: Negation & Forbidden Element Adherence (4 prompts)
    # -------------------------------------------------------------
    {
        "id": "negation_01",
        "category": "Negation & Exclusions",
        "prompt": "a tranquil empty mountain valley meadow in spring with wildflowers, babbling brook, distant snow-capped mountains, overcast sky",
        "negative_prompt": "people, person, human, animals, buildings, houses, cars, roads, vehicles, fence",
        "focus": "Strict negative prompt suppression: absolute absence of humans, vehicles, or structures",
        "expected_elements": ["empty mountain meadow", "wildflowers", "brook", "mountains"],
    },
    {
        "id": "negation_02",
        "category": "Negation & Exclusions",
        "prompt": "a modern pristine glass kitchen dining table, empty transparent glass surface, wooden legs, morning sunlight from window",
        "negative_prompt": "plates, food, cups, dishes, cutlery, chairs, clutter, bowls, napkins, table runner",
        "focus": "Empty table verification: suppression of kitchenware, dining accessories, or chairs",
        "expected_elements": ["pristine glass table", "empty surface", "wooden legs", "sunlight"],
    },
    {
        "id": "negation_03",
        "category": "Negation & Exclusions",
        "prompt": "an ancient abandoned stone temple courtyard overgrown with moss and ivy vines, stone archway, broken cobblestone floor",
        "negative_prompt": "modern technology, electrical wires, lights, tourists, trash, metal poles, concrete",
        "focus": "Period purity: suppression of modern electrical/industrial artifacts",
        "expected_elements": ["stone temple courtyard", "overgrown moss", "ivy vines", "cobblestones"],
    },
    {
        "id": "negation_04",
        "category": "Negation & Exclusions",
        "prompt": "studio product photo of a single polished stainless steel spoon centered on a solid matte gray background",
        "negative_prompt": "fork, knife, plate, food, reflection of photographer, scratches, multiple spoons",
        "focus": "Singular object purity: zero secondary cutlery (no forks, no knives, no plates)",
        "expected_elements": ["single stainless steel spoon", "solid matte gray background"],
    },

    # -------------------------------------------------------------
    # Category 13: Fine Geometric Structures & Contrast (3 prompts)
    # -------------------------------------------------------------
    {
        "id": "geometry_01",
        "category": "Fine Geometry",
        "prompt": "high-contrast architectural photograph of a geodesic dome structure composed of interlocking equilateral triangular glass panels, framed against an intense sunset sky",
        "negative_prompt": "crooked triangles, blurry frame, melted glass, cartoon, low quality",
        "focus": "Triangular tessellation regularity, structural steel strut straightness",
        "expected_elements": ["geodesic dome", "triangular glass panels", "structural struts", "sunset sky"],
    },
    {
        "id": "geometry_02",
        "category": "Fine Geometry",
        "prompt": "top-down macro photograph of an intricate spiral nautilus shell sliced in half, showing perfect logarithmic chamber spiral geometry, mother-of-pearl iridescent interior",
        "negative_prompt": "asymmetrical, broken chambers, flat colors, blurry, cartoon",
        "focus": "Logarithmic spiral mathematical continuity, delicate septum chamber walls",
        "expected_elements": ["sliced nautilus shell", "logarithmic spiral", "chambers", "mother-of-pearl"],
    },
    {
        "id": "geometry_03",
        "category": "Fine Geometry",
        "prompt": "clean black and white studio photograph of a polished metal wireframe icosahedron casting complex intersecting linear shadow patterns on a pure white surface",
        "negative_prompt": "bent wires, broken vertices, color, blurry shadows, low resolution",
        "focus": "Polyhedral symmetry, straight wire edges, sharp geometric shadow intersections",
        "expected_elements": ["wireframe icosahedron", "straight edges", "intersecting linear shadows", "white surface"],
    },
]
