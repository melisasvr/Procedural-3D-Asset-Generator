import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
import math
from abc import ABC, abstractmethod
from typing import List, Tuple, Dict, Any
from dataclasses import dataclass
import trimesh
from scipy.spatial import Voronoi

# Pure Python Perlin noise implementation (no external dependencies!)
class PerlinNoise:
    def __init__(self, seed=0):
        np.random.seed(seed)
        # Create permutation table
        p = list(range(256))
        np.random.shuffle(p)
        self.p = p + p  # Duplicate for overflow
        
    def fade(self, t):
        """Fade function for smooth interpolation"""
        return t * t * t * (t * (t * 6 - 15) + 10)
    
    def lerp(self, a, b, t):
        """Linear interpolation"""
        return a + t * (b - a)
    
    def grad(self, hash_val, x, y, z=0):
        """Gradient function"""
        h = hash_val & 15
        u = x if h < 8 else y
        v = y if h < 4 else (x if h == 12 or h == 14 else z)
        return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)
    
    def noise2d(self, x, y):
        """2D Perlin noise"""
        # Find unit cube containing point
        X = int(x) & 255
        Y = int(y) & 255
        
        # Find relative position in cube
        x -= int(x)
        y -= int(y)
        
        # Compute fade curves
        u = self.fade(x)
        v = self.fade(y)
        
        # Hash coordinates
        A = self.p[X] + Y
        B = self.p[X + 1] + Y
        
        # Blend results from 4 corners
        return self.lerp(
            self.lerp(
                self.grad(self.p[A], x, y),
                self.grad(self.p[B], x - 1, y), u
            ),
            self.lerp(
                self.grad(self.p[A + 1], x, y - 1),
                self.grad(self.p[B + 1], x - 1, y - 1), u
            ), v
        )
    
    def noise3d(self, x, y, z):
        """3D Perlin noise"""
        # Find unit cube containing point
        X = int(x) & 255
        Y = int(y) & 255
        Z = int(z) & 255
        
        # Find relative position in cube
        x -= int(x)
        y -= int(y)
        z -= int(z)
        
        # Compute fade curves
        u = self.fade(x)
        v = self.fade(y)
        w = self.fade(z)
        
        # Hash coordinates
        A = self.p[X] + Y
        AA = self.p[A] + Z
        AB = self.p[A + 1] + Z
        B = self.p[X + 1] + Y
        BA = self.p[B] + Z
        BB = self.p[B + 1] + Z
        
        # Blend results from 8 corners
        return self.lerp(
            self.lerp(
                self.lerp(
                    self.grad(self.p[AA], x, y, z),
                    self.grad(self.p[BA], x - 1, y, z), u
                ),
                self.lerp(
                    self.grad(self.p[AB], x, y - 1, z),
                    self.grad(self.p[BB], x - 1, y - 1, z), u
                ), v
            ),
            self.lerp(
                self.lerp(
                    self.grad(self.p[AA + 1], x, y, z - 1),
                    self.grad(self.p[BA + 1], x - 1, y, z - 1), u
                ),
                self.lerp(
                    self.grad(self.p[AB + 1], x, y - 1, z - 1),
                    self.grad(self.p[BB + 1], x - 1, y - 1, z - 1), u
                ), v
            ), w
        )
    
    def octave_noise2d(self, x, y, octaves=4, persistence=0.5, lacunarity=2.0):
        """Multi-octave 2D noise"""
        value = 0
        amplitude = 1
        frequency = 1
        max_value = 0
        
        for _ in range(octaves):
            value += self.noise2d(x * frequency, y * frequency) * amplitude
            max_value += amplitude
            amplitude *= persistence
            frequency *= lacunarity
        
        return value / max_value
    
    def octave_noise3d(self, x, y, z, octaves=4, persistence=0.5, lacunarity=2.0):
        """Multi-octave 3D noise"""
        value = 0
        amplitude = 1
        frequency = 1
        max_value = 0
        
        for _ in range(octaves):
            value += self.noise3d(x * frequency, y * frequency, z * frequency) * amplitude
            max_value += amplitude
            amplitude *= persistence
            frequency *= lacunarity
        
        return value / max_value

# Convenience functions to match the original noise library API
def pnoise2(x, y, octaves=1, persistence=0.5, lacunarity=2.0, base=0):
    noise = PerlinNoise(base)
    return noise.octave_noise2d(x, y, octaves, persistence, lacunarity)

def pnoise3(x, y, z, octaves=1, persistence=0.5, lacunarity=2.0, base=0):
    noise = PerlinNoise(base)
    return noise.octave_noise3d(x, y, z, octaves, persistence, lacunarity)

@dataclass
class AssetParameters:
    """Base class for asset generation parameters"""
    seed: int = 42

@dataclass
class TerrainParameters(AssetParameters):
    """Parameters for terrain generation"""
    width: int = 100
    height: int = 100
    scale: float = 50.0
    octaves: int = 6
    persistence: float = 0.5
    lacunarity: float = 2.0
    height_multiplier: float = 20.0

@dataclass
class TreeParameters(AssetParameters):
    """Parameters for L-system tree generation"""
    iterations: int = 4
    angle: float = 25.0
    length_ratio: float = 0.7
    trunk_length: float = 10.0
    branch_thickness: float = 1.0

@dataclass
class BuildingParameters(AssetParameters):
    """Parameters for building generation"""
    base_width: float = 10.0
    base_depth: float = 10.0
    floors: int = 5
    floor_height: float = 3.0
    window_probability: float = 0.7
    balcony_probability: float = 0.3

@dataclass
class RockParameters(AssetParameters):
    """Parameters for rock generation"""
    base_radius: float = 5.0
    roughness: float = 0.3
    detail_level: int = 3
    vertices: int = 20

class ProceduralAsset3D(ABC):
    """Abstract base class for procedural 3D assets"""
    
    @abstractmethod
    def generate(self, params: AssetParameters) -> Dict[str, Any]:
        """Generate the 3D asset based on parameters"""
        pass
    
    @abstractmethod
    def get_mesh(self) -> trimesh.Trimesh:
        """Return the generated mesh"""
        pass

class TerrainGenerator(ProceduralAsset3D):
    """Generates terrain using Perlin noise"""
    
    def __init__(self):
        self.vertices = None
        self.faces = None
        self.heights = None
    
    def generate(self, params: TerrainParameters) -> Dict[str, Any]:
        """Generate terrain using multi-octave Perlin noise"""
        np.random.seed(params.seed)
        
        # Instantiate the PerlinNoise object ONCE
        perlin_noise_generator = PerlinNoise(params.seed)
        
        # Generate height map using Perlin noise
        heights = np.zeros((params.height, params.width))
        
        for y in range(params.height):
            for x in range(params.width):
                # Use the correct parameter order: x, y, octaves, persistence, lacunarity
                height = perlin_noise_generator.octave_noise2d(
                    x * 1.0 / params.scale,
                    y * 1.0 / params.scale,
                    octaves=params.octaves,
                    persistence=params.persistence,
                    lacunarity=params.lacunarity,
                ) * params.height_multiplier
                
                heights[y][x] = height
        
        # Generate vertices
        vertices = []
        for y in range(params.height):
            for x in range(params.width):
                vertices.append([x - params.width/2, heights[y][x], y - params.height/2])
        
        # Generate faces (triangulation)
        faces = []
        for y in range(params.height - 1):
            for x in range(params.width - 1):
                # Two triangles per quad
                v1 = y * params.width + x
                v2 = v1 + 1
                v3 = (y + 1) * params.width + x
                v4 = v3 + 1
                
                faces.append([v1, v3, v2])
                faces.append([v2, v3, v4])
        
        self.vertices = np.array(vertices)
        self.faces = np.array(faces)
        self.heights = heights
        
        return {
            'vertices': self.vertices,
            'faces': self.faces,
            'heights': heights,
            'type': 'terrain'
        }
    
    def get_mesh(self) -> trimesh.Trimesh:
        """Return terrain as trimesh"""
        if self.vertices is None:
            raise ValueError("Generate terrain first")
        return trimesh.Trimesh(vertices=self.vertices, faces=self.faces)

class LSystemTreeGenerator(ProceduralAsset3D):
    """Generates trees using L-systems"""
    
    def __init__(self):
        self.branches = []
        self.mesh = None
    
    def generate(self, params: TreeParameters) -> Dict[str, Any]:
        """Generate tree using L-system rules"""
        np.random.seed(params.seed)
        random.seed(params.seed)
        
        # L-system rules for tree generation
        axiom = "F"
        rules = {
            'F': 'F[+F]F[-F][F]'
        }
        
        # Generate L-system string
        current = axiom
        for _ in range(params.iterations):
            next_gen = ""
            for char in current:
                if char in rules:
                    next_gen += rules[char]
                else:
                    next_gen += char
            current = next_gen
        
        # Interpret L-system to generate 3D structure
        self.branches = []
        stack = []
        position = np.array([0.0, 0.0, 0.0])
        direction = np.array([0.0, 1.0, 0.0])
        length = params.trunk_length
        thickness = params.branch_thickness
        
        for char in current:
            if char == 'F':
                # Draw forward
                new_position = position + direction * length
                self.branches.append({
                    'start': position.copy(),
                    'end': new_position.copy(),
                    'thickness': thickness
                })
                position = new_position
                length *= params.length_ratio
                thickness *= 0.8
                
            elif char == '+':
                # Turn right
                angle = np.radians(params.angle + random.uniform(-5, 5))
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                direction = np.array([
                    direction[0] * cos_a - direction[2] * sin_a,
                    direction[1],
                    direction[0] * sin_a + direction[2] * cos_a
                ])
                
            elif char == '-':
                # Turn left
                angle = np.radians(-params.angle + random.uniform(-5, 5))
                cos_a, sin_a = np.cos(angle), np.sin(angle)
                direction = np.array([
                    direction[0] * cos_a - direction[2] * sin_a,
                    direction[1],
                    direction[0] * sin_a + direction[2] * cos_a
                ])
                
            elif char == '[':
                # Save state
                stack.append((position.copy(), direction.copy(), length, thickness))
                
            elif char == ']':
                # Restore state
                if stack:
                    position, direction, length, thickness = stack.pop()
        
        # Generate mesh from branches
        self._generate_branch_mesh()
        
        return {
            'branches': self.branches,
            'type': 'tree'
        }
    
    def _generate_branch_mesh(self):
        """Convert branches to 3D mesh"""
        vertices = []
        faces = []
        vertex_count = 0
        
        for branch in self.branches:
            start = branch['start']
            end = branch['end']
            thickness = max(branch['thickness'], 0.1)
            
            # Create cylindrical branch
            direction = end - start
            length = np.linalg.norm(direction)
            
            if length > 0:
                direction /= length
                
                # Create perpendicular vectors
                if abs(direction[1]) < 0.9:
                    perp1 = np.cross(direction, [0, 1, 0])
                else:
                    perp1 = np.cross(direction, [1, 0, 0])
                perp1 /= np.linalg.norm(perp1)
                perp2 = np.cross(direction, perp1)
                
                # Generate cylinder vertices
                sides = 8
                for i in range(sides):
                    angle = 2 * np.pi * i / sides
                    offset = thickness * (np.cos(angle) * perp1 + np.sin(angle) * perp2)
                    vertices.append(start + offset)
                    vertices.append(end + offset * 0.8)  # Taper the branch
                
                # Generate faces
                for i in range(sides):
                    next_i = (i + 1) % sides
                    v1 = vertex_count + i * 2
                    v2 = vertex_count + i * 2 + 1
                    v3 = vertex_count + next_i * 2
                    v4 = vertex_count + next_i * 2 + 1
                    
                    faces.append([v1, v3, v2])
                    faces.append([v2, v3, v4])
                
                vertex_count += sides * 2
        
        if vertices:
            self.mesh = trimesh.Trimesh(vertices=np.array(vertices), faces=np.array(faces))
        else:
            # Create a simple trunk if no branches
            self.mesh = trimesh.creation.cylinder(radius=1, height=10)
    
    def get_mesh(self) -> trimesh.Trimesh:
        """Return tree as trimesh"""
        if self.mesh is None:
            raise ValueError("Generate tree first")
        return self.mesh

class BuildingGenerator(ProceduralAsset3D):
    """Generates buildings using parametric rules"""
    
    def __init__(self):
        self.mesh = None
    
    def generate(self, params: BuildingParameters) -> Dict[str, Any]:
        """Generate building with floors, windows, and details"""
        np.random.seed(params.seed)
        random.seed(params.seed)
        
        vertices = []
        faces = []
        
        # Generate base structure
        total_height = params.floors * params.floor_height
        
        # Create building base
        base_mesh = trimesh.creation.box(
            extents=[params.base_width, total_height, params.base_depth]
        )
        
        # Add floor details
        floor_meshes = []
        for floor in range(params.floors):
            y_offset = floor * params.floor_height
            
            # Add windows
            if random.random() < params.window_probability:
                window_mesh = self._create_windows(params, y_offset)
                floor_meshes.append(window_mesh)
            
            # Add balconies
            if floor > 0 and random.random() < params.balcony_probability:
                balcony_mesh = self._create_balcony(params, y_offset)
                floor_meshes.append(balcony_mesh)
        
        # Combine all meshes
        all_meshes = [base_mesh] + floor_meshes
        self.mesh = trimesh.util.concatenate(all_meshes)
        
        return {
            'building_mesh': self.mesh,
            'floors': params.floors,
            'type': 'building'
        }
    
    def _create_windows(self, params: BuildingParameters, y_offset: float):
        """Create windows for a floor"""
        windows = []
        window_width = 1.5
        window_height = 2.0
        window_depth = 0.2
        
        # Front and back walls
        for side in [-1, 1]:
            z_pos = side * (params.base_depth / 2 + window_depth / 2)
            for i in range(int(params.base_width // 3)):
                x_pos = -params.base_width/2 + (i + 1) * 3
                window = trimesh.creation.box(
                    extents=[window_width, window_height, window_depth]
                )
                window.apply_translation([x_pos, y_offset + 1, z_pos])
                windows.append(window)
        
        return trimesh.util.concatenate(windows) if windows else trimesh.Trimesh()
    
    def _create_balcony(self, params: BuildingParameters, y_offset: float):
        """Create balcony for a floor"""
        balcony_width = params.base_width * 0.8
        balcony_depth = 2.0
        balcony_thickness = 0.2
        
        balcony = trimesh.creation.box(
            extents=[balcony_width, balcony_thickness, balcony_depth]
        )
        balcony.apply_translation([0, y_offset, params.base_depth/2 + balcony_depth/2])
        
        return balcony
    
    def get_mesh(self) -> trimesh.Trimesh:
        """Return building as trimesh"""
        if self.mesh is None:
            raise ValueError("Generate building first")
        return self.mesh

class RockGenerator(ProceduralAsset3D):
    """Generates rocks using fractal geometry and noise"""
    
    def __init__(self):
        self.mesh = None
    
    def generate(self, params: RockParameters) -> Dict[str, Any]:
        """Generate rock using subdivided icosphere with noise displacement"""
        np.random.seed(params.seed)
        
        # Instantiate the PerlinNoise object ONCE
        perlin_noise_generator = PerlinNoise(params.seed)
        
        # Start with icosphere
        self.mesh = trimesh.creation.icosphere(
            subdivisions=params.detail_level,
            radius=params.base_radius
        )
        
        # Apply noise-based displacement
        vertices = self.mesh.vertices.copy()
        
        for i, vertex in enumerate(vertices):
            # Calculate spherical coordinates
            r = np.linalg.norm(vertex)
            if r > 0:
                # Add fractal noise
                noise_value = 0
                amplitude = params.roughness
                frequency = 1.0
                
                for octave in range(4):
                    # Use the single instance for noise calculation
                    noise_value += perlin_noise_generator.noise3d(
                        vertex[0] * frequency * 0.1,
                        vertex[1] * frequency * 0.1,
                        vertex[2] * frequency * 0.1
                    ) * amplitude
                    amplitude *= 0.5
                    frequency *= 2.0
                
                # Displace vertex
                displacement = 1.0 + noise_value
                vertices[i] = vertex * displacement
        
        self.mesh.vertices = vertices
        
        # Additional random perturbations for more organic look
        for i in range(len(vertices)):
            perturbation = np.random.normal(0, params.roughness * 0.1, 3)
            vertices[i] += perturbation
        
        self.mesh.vertices = vertices
        self.mesh.fix_normals()
        
        return {
            'rock_mesh': self.mesh,
            'type': 'rock'
        }
    
    def get_mesh(self) -> trimesh.Trimesh:
        """Return rock as trimesh"""
        if self.mesh is None:
            raise ValueError("Generate rock first")
        return self.mesh

class CityGenerator:
    """Generates entire cities with roads, buildings, and layout"""
    
    def __init__(self):
        self.buildings = []
        self.roads = []
        self.city_mesh = None
    
    def generate(self, width: int = 50, height: int = 50, building_density: float = 0.3, seed: int = 42):
        """Generate a procedural city"""
        np.random.seed(seed)
        random.seed(seed)
        
        # Generate road network using Voronoi diagram
        self._generate_roads(width, height)
        
        # Place buildings
        self._place_buildings(width, height, building_density)
        
        # Combine into single mesh
        all_meshes = []
        
        # Add roads
        for road in self.roads:
            road_mesh = trimesh.creation.box(
                extents=[road['width'], 0.1, road['length']]
            )
            road_mesh.apply_translation([road['x'], 0, road['z']])
            all_meshes.append(road_mesh)
        
        # Add buildings
        for building_data in self.buildings:
            all_meshes.append(building_data['mesh'])
        
        if all_meshes:
            self.city_mesh = trimesh.util.concatenate(all_meshes)
        
        return {
            'city_mesh': self.city_mesh,
            'buildings': len(self.buildings),
            'roads': len(self.roads),
            'type': 'city'
        }
    
    def _generate_roads(self, width: int, height: int):
        """Generate road network"""
        # Create main roads (grid pattern with some randomness)
        road_spacing = 15
        
        # Horizontal roads
        for y in range(0, height, road_spacing):
            y_pos = y + random.uniform(-3, 3)
            self.roads.append({
                'x': 0, 'z': y_pos - height/2,
                'width': width, 'length': 2
            })
        
        # Vertical roads
        for x in range(0, width, road_spacing):
            x_pos = x + random.uniform(-3, 3)
            self.roads.append({
                'x': x_pos - width/2, 'z': 0,
                'width': 2, 'length': height
            })
    
    def _place_buildings(self, width: int, height: int, density: float):
        """Place buildings in the city"""
        building_gen = BuildingGenerator()
        
        grid_size = 8
        for x in range(-width//2, width//2, grid_size):
            for z in range(-height//2, height//2, grid_size):
                if random.random() < density:
                    # Random building parameters
                    params = BuildingParameters(
                        base_width=random.uniform(4, 12),
                        base_depth=random.uniform(4, 12),
                        floors=random.randint(2, 8),
                        floor_height=random.uniform(2.5, 4),
                        seed=random.randint(1, 1000)
                    )
                    
                    building_gen.generate(params)
                    building_mesh = building_gen.get_mesh()
                    
                    # Position building
                    offset_x = x + random.uniform(-2, 2)
                    offset_z = z + random.uniform(-2, 2)
                    building_mesh.apply_translation([offset_x, params.floors * params.floor_height / 2, offset_z])
                    
                    self.buildings.append({
                        'mesh': building_mesh,
                        'position': [offset_x, 0, offset_z],
                        'params': params
                    })

class ProceduralAssetEngine:
    """Main engine for managing all procedural asset generators"""
    
    def __init__(self):
        self.generators = {
            'terrain': TerrainGenerator(),
            'tree': LSystemTreeGenerator(),
            'building': BuildingGenerator(),
            'rock': RockGenerator(),
            'city': CityGenerator()
        }
        self.generated_assets = {}
    
    def generate_asset(self, asset_type: str, parameters: AssetParameters) -> Dict[str, Any]:
        """Generate an asset of the specified type"""
        if asset_type not in self.generators:
            raise ValueError(f"Unknown asset type: {asset_type}")
        
        result = self.generators[asset_type].generate(parameters)
        self.generated_assets[asset_type] = result
        
        return result
    
    def get_mesh(self, asset_type: str) -> trimesh.Trimesh:
        """Get the mesh for a generated asset"""
        if asset_type not in self.generators:
            raise ValueError(f"Unknown asset type: {asset_type}")
        
        return self.generators[asset_type].get_mesh()
    
    def export_asset(self, asset_type: str, filename: str, format: str = 'obj'):
        """Export generated asset to file"""
        mesh = self.get_mesh(asset_type)
        if format.lower() == 'obj':
            mesh.export(filename)
        elif format.lower() == 'stl':
            mesh.export(filename)
        else:
            raise ValueError(f"Unsupported export format: {format}")
    
    def visualize_asset(self, asset_type: str, show_wireframe: bool = False):
        """Visualize the generated asset"""
        if asset_type not in self.generated_assets:
            raise ValueError(f"No generated asset of type: {asset_type}")
        
        mesh = self.get_mesh(asset_type)
        
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot the mesh
        if show_wireframe:
            # Show wireframe
            for face in mesh.faces:
                vertices = mesh.vertices[face]
                # Close the triangle
                vertices = np.vstack([vertices, vertices[0]])
                ax.plot(vertices[:, 0], vertices[:, 1], vertices[:, 2], 'b-', alpha=0.6)
        else:
            # Show solid surface
            ax.plot_trisurf(
                mesh.vertices[:, 0], 
                mesh.vertices[:, 1], 
                mesh.vertices[:, 2],
                triangles=mesh.faces,
                alpha=0.8,
                cmap='viridis'
            )
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'Procedural {asset_type.capitalize()}')
        
        plt.show()

# Example usage and demonstration
def demo_procedural_assets():
    """Demonstrate the procedural asset generation system"""
    engine = ProceduralAssetEngine()
    
    print("=== Procedural 3D Asset Generation Demo ===\n")
    
    # Generate terrain
    print("1. Generating terrain...")
    terrain_params = TerrainParameters(
        width=50, height=50, scale=20.0, octaves=6,
        persistence=0.5, lacunarity=2.0, height_multiplier=15.0
    )
    terrain_result = engine.generate_asset('terrain', terrain_params)
    print(f"   Generated terrain with {len(terrain_result['vertices'])} vertices")
    
    # Generate tree
    print("2. Generating L-system tree...")
    tree_params = TreeParameters(
        iterations=4, angle=25.0, length_ratio=0.7,
        trunk_length=8.0, branch_thickness=1.0
    )
    tree_result = engine.generate_asset('tree', tree_params)
    print(f"   Generated tree with {len(tree_result['branches'])} branches")
    
    # Generate building
    print("3. Generating building...")
    building_params = BuildingParameters(
        base_width=8.0, base_depth=12.0, floors=6,
        floor_height=3.5, window_probability=0.8
    )
    building_result = engine.generate_asset('building', building_params)
    print(f"   Generated building with {building_params.floors} floors")
    
    # Generate rock
    print("4. Generating rock...")
    rock_params = RockParameters(
        base_radius=3.0, roughness=0.4, detail_level=2
    )
    rock_result = engine.generate_asset('rock', rock_params)
    print(f"   Generated rock with organic surface")
    
    # Generate city
    print("5. Generating city...")
    city_result = engine.generators['city'].generate(
        width=40, height=40, building_density=0.4
    )
    print(f"   Generated city with {city_result['buildings']} buildings and {city_result['roads']} roads")
    
    print("\n=== Generation Complete ===")
    print("You can now:")
    print("- Visualize assets: engine.visualize_asset('terrain')")
    print("- Export to files: engine.export_asset('building', 'my_building.obj')")
    print("- Adjust parameters and regenerate for different results")
    
    return engine

if __name__ == "__main__":
    # Run the demo
    asset_engine = demo_procedural_assets()
    
    # Example of parameter tweaking
    print("\n=== Parameter Tweaking Example ===")
    
    # Generate multiple terrains with different parameters
    terrains = []
    for i, roughness in enumerate([0.3, 0.5, 0.7]):
        params = TerrainParameters(
            width=30, height=30, scale=15.0,
            persistence=roughness, height_multiplier=10.0,
            seed=i
        )
        result = asset_engine.generate_asset('terrain', params)
        terrains.append(result)
        print(f"Generated terrain variant {i+1} with roughness {roughness}")
    
    print("\nTry tweaking parameters and regenerating assets!")
    print("The system supports real-time parameter adjustment for interactive design.")