# IIIT Bhagalpur photo study

Open viewer.html offline and drag to rotate each facade. The render directory contains five perspective sequences (GIF), stills (PNG) and textured Wavefront models. Keep each OBJ, MTL and numbered JPG together.

Run from the extracted project directory with NumPy and Pillow installed.

    python vision.py campus
    python campus_viewer.py

The campus command uses manually annotated image corners, perspective rectification, approximate planar geometry and a depth buffer. The calibrated training pipeline remains available through the other commands. No camera measurements, back faces or surveyed dimensions were available. Do not use these models for measurements or navigation.

The nine public files in photos are a selection, not an exhaustive crawl. Five public images supply textures. Academic block uses academic-east and academic-west, tower uses tower, entrance uses hostel-entry, and residence uses boys-hostel. East and west are file labels only. The other four are reference images from visits and a courtyard. Older site-visit photos may show construction. The residence and entrance may show parts of the same building.

See sources.json for original URLs, dimensions and SHA-256 hashes. Sources include IIIT Bhagalpur, its Student Gymkhana Council, The Bihar Index and Yappe. Rights remain with the respective photographers. Verify reuse rights before public distribution.


## Glass building
The additional user photograph is photos/glass.png. Run python glass_render.py from the project root to regenerate its OBJ, PNG and GIF. The limited camera sweep uses 34 triangles with manually estimated depths and the original photograph as texture. The back and occluded surfaces are unknown. Keep the photos and render folders together when opening the OBJ.
