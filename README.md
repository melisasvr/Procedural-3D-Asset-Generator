# 📝 Procedural 3D Asset Generator
- This is a Python-based procedural asset generation engine that creates a variety of 3D models, including terrain, trees, buildings, rocks, and cities.
- The engine uses different algorithms for each asset type, such as Perlin noise for terrain, L-systems for trees, and Voronoi diagrams for cities. 🏙️

## 🚀 Key Features
- Modular Design: The engine is built with a class-based structure, making it easy to add new asset generators or modify existing ones.
- Parametric Generation: Assets are created from a set of parameters, allowing for endless variations by simply adjusting values like octaves, persistence, roughness, or floor_count. ⛰️
- Pure Python Noise: Includes a pure Python implementation of Perlin noise, removing the need for external C/C++ libraries.
- Trimesh Integration: Utilizes the trimesh library for efficient mesh manipulation, visualization, and export. 🌲
- Visualization & Export: Assets can be visualized in a 3D plot or exported to common file formats like .obj or .stl.

## ⚙️ Requirements
- The project has the following Python dependencies:
- numpy: For numerical operations, especially with arrays.
- matplotlib: For 3D plotting and visualization.
- trimesh: For creating, manipulating, and exporting 3D meshes.
- scipy: For Voronoi diagram generation (used in the city generator).
- You can install all required packages using pip:
- `pip install numpy matplotlib trimesh scipy`

## 💻 How to Run
1. Save the code: Save the provided Python code into a file named main.py.
2. Run from the terminal: Execute the file from your terminal or command prompt
- `python main.py`
3. Explore the Demo: The `if __name__ == "__main__":` block at the end of the script contains a demonstration that generates all asset types and shows examples of parameter tweaking.

  ## 📂 Code Structure
- PerlinNoise class: A standalone implementation of Perlin noise for generating pseudo-random, organic patterns.
- ProceduralAsset3D (Abstract Class): Defines the interface for all asset generators. Each generator must implement a generate() and get_mesh() method.
- Parameter Classes (TerrainParameters, etc.): Dataclasses that hold the configurable parameters for each asset type.
- Generator Classes (TerrainGenerator, LSystemTreeGenerator, etc.): Classes that contain the specific logic for generating each asset.
- ProceduralAssetEngine: A central class that manages all the generators and provides high-level methods for generating, getting meshes, exporting, and visualizing assets. 🏞️

## 🧱 Asset Generators
- Terrain
- Uses 2D multi-octave Perlin noise to create a heightmap that is then converted into a 3D mesh. You can control the scale, octaves, persistence, and height_multiplier to create different landscapes, from smooth rolling hills to jagged mountains.
- Trees
- Generates tree structures using a simple L-system. The iterations and angle parameters control the complexity and shape of the tree. 🌳
- Buildings
- Creates buildings with a simple parametric approach. You can specify the base_width, base_depth, and floors, and the generator will add details like windows and balconies based on probability. 🏢
- Rocks
- Generates rocks by subdividing an icosphere and displacing its vertices using 3D Perlin noise. The roughness and detail_level parameters determine the rock's shape and surface complexity. 🪨
- City
- Generates a basic city layout by creating a grid of roads and then populating the empty spaces with buildings. 🌆

## 🚨 Known Issues
- Terrain and Rock Generation are not working as expected. The initial code for the Terrain and Rock generators had a logical error that prevented changes to their parameters from having a visible effect.
- This issue has been addressed in the latest code. 👍

## 🤝 Contributing
- Feel free to fork and enhance the prediction model. Suggested improvements:
- Additional circuit-specific factors
- Enhanced weather modeling
- Driver psychology quantification
- Real-time data integration
