import pygame
import numpy as np

# --- Pygame Initialization ---
pygame.init()
screen_width, screen_height = 800, 600
screen = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("Sequential Loop Subdivision")
black = (0, 0, 0)
white = (255, 255, 255)
blue = (0, 0, 255)    # For new edge points
red = (255, 0, 0)     # For adjusted old vertex points
clock = pygame.time.Clock()

# --- 3D Geometry (A larger Tetrahedron) ---
# A simple tetrahedron centered at the origin
vertices = np.array([
    [100, 100, 100], [-100, -100, 100], [-100, 100, -100], [100, -100, -100]
], dtype=float) * 1.5

faces = [
    [0, 1, 2],  # Bottom-front-left face
    [0, 3, 1],  # Bottom-front-right face
    [0, 2, 3],  # Top face
    [1, 3, 2]   # Back-right-left face
]

edges = [
    [0, 1], [0, 2], [0, 3],
    [1, 2], [1, 3], [2, 3]
]

# --- 3D to 2D Projection ---
def project(vertex, camera_pos, focal_length):
    """
    Performs a simple perspective projection.
    """
    x, y, z = vertex[0] - camera_pos[0], vertex[1] - camera_pos[1], vertex[2] - camera_pos[2]
    if z <= 0:
        return None
    scale_x = focal_length / z
    scale_y = focal_length / z
    x_proj = x * scale_x + screen_width // 2
    y_proj = -y * scale_y + screen_height // 2
    return [int(x_proj), int(y_proj)]

# --- Loop Subdivision Calculation ---
def calculate_subdivision_points(vertices, faces, edges):
    """
    Calculates all new points for one subdivision step.
    """
    edge_to_faces = {}
    for face_idx, face in enumerate(faces):
        for i in range(3):
            v1, v2 = face[i], face[(i + 1) % 3]
            edge = tuple(sorted((v1, v2)))
            if edge not in edge_to_faces:
                edge_to_faces[edge] = []
            edge_to_faces[edge].append(face_idx)
            
    # 1. Compute New Edge Vertices
    edge_points = []
    old_to_new_edge_map = {}
    for i, edge in enumerate(edges):
        v1_idx, v2_idx = edge
        v1, v2 = vertices[v1_idx], vertices[v2_idx]
        adj_faces = edge_to_faces.get(tuple(sorted(edge)), [])
        if len(adj_faces) == 2:
            face1 = faces[adj_faces[0]]
            face2 = faces[adj_faces[1]]
            v3 = [v for v in face1 if v not in edge][0]
            v4 = [v for v in face2 if v not in edge][0]
            edge_point = (3.0 / 8.0) * (v1 + v2) + (1.0 / 8.0) * (vertices[v3] + vertices[v4])
        else: # Boundary edge, simple average
            edge_point = (v1 + v2) / 2.0
        edge_points.append(edge_point)
        old_to_new_edge_map[tuple(sorted(edge))] = i
        
    # 2. Adjust Old Vertex Positions
    old_to_new_vertex_map = {}
    adjusted_vertices = []
    
    vertex_neighbors = {}
    for edge in edges:
        v1, v2 = edge
        if v1 not in vertex_neighbors: vertex_neighbors[v1] = set()
        if v2 not in vertex_neighbors: vertex_neighbors[v2] = set()
        vertex_neighbors[v1].add(v2)
        vertex_neighbors[v2].add(v1)
    
    for i, v in enumerate(vertices):
        n = len(vertex_neighbors.get(i, []))
        if n > 0:
            beta = (1.0 / n) * (5.0 / 8.0 - (3.0 / 8.0 + (1.0 / 4.0) * np.cos(2 * np.pi / n))**2)
            neighbor_sum = np.sum([vertices[j] for j in vertex_neighbors[i]], axis=0)
            new_v = (1.0 - n * beta) * v + beta * neighbor_sum
        else:
            new_v = v
            
        adjusted_vertices.append(new_v)
        old_to_new_vertex_map[i] = len(edge_points) + i
        
    # Combine old and new points
    new_vertices = edge_points + adjusted_vertices
    
    # 3. Create New Faces and Edges
    new_faces = []
    new_edges = set()
    
    for face in faces:
        v0, v1, v2 = face
        
        e01 = old_to_new_edge_map[tuple(sorted((v0, v1)))]
        e12 = old_to_new_edge_map[tuple(sorted((v1, v2)))]
        e20 = old_to_new_edge_map[tuple(sorted((v2, v0)))]
        
        nv0 = old_to_new_vertex_map[v0]
        nv1 = old_to_new_vertex_map[v1]
        nv2 = old_to_new_vertex_map[v2]
        
        # Create 4 new triangles
        new_faces.append([e01, nv1, e12])
        new_faces.append([e12, nv2, e20])
        new_faces.append([e20, nv0, e01])
        new_faces.append([e01, e12, e20])

    for face in new_faces:
        for i in range(3):
            v1, v2 = face[i], face[(i + 1) % 3]
            new_edges.add(tuple(sorted((v1, v2))))

    return np.array(new_vertices), new_faces, [list(e) for e in new_edges], edge_points, adjusted_vertices

# --- Main Game Loop ---
running = True
subdivision_level = 0
step = 0
max_subdivisions = 5
current_vertices = vertices.copy()
current_faces = faces.copy()
current_edges = edges.copy()
camera_pos = np.array([0, 0, -500], dtype=float)
focal_length = 400
calculated_points = {'edge': [], 'vertex': []}

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
            if step == 0:
                if subdivision_level < max_subdivisions:
                    # Calculate all points for the next subdivision step
                    _, _, _, ep, av = calculate_subdivision_points(current_vertices, current_faces, current_edges)
                    calculated_points = {'edge': ep, 'vertex': av}
                    step += 1
                    print("Step 1: Displaying New Edge Points (Blue)")
            elif step == 1:
                step += 1
                print("Step 2: Displaying Adjusted Old Vertices (Red)")
            elif step == 2:
                # Apply the full subdivision
                current_vertices, current_faces, current_edges, _, _ = calculate_subdivision_points(current_vertices, current_faces, current_edges)
                subdivision_level += 1
                step = 0
                print(f"Step 3: Applied Subdivision Level {subdivision_level}. Ready for next level.")
            
        if event.type == pygame.KEYDOWN and event.key == pygame.K_r: # Reset
            subdivision_level = 0
            step = 0
            current_vertices = vertices.copy()
            current_faces = faces.copy()
            current_edges = edges.copy()
            calculated_points = {'edge': [], 'vertex': []}
            print("Mesh Reset.")

    # Simple rotation for visualization
    rotation_speed = 0.01
    rotation_matrix = np.array([
        [np.cos(rotation_speed), 0, np.sin(rotation_speed)],
        [0, 1, 0],
        [-np.sin(rotation_speed), 0, np.cos(rotation_speed)]
    ])
    current_vertices = np.dot(current_vertices, rotation_matrix)
    
    for key in calculated_points:
        if isinstance(calculated_points[key], list) and calculated_points[key]:
            calculated_points[key] = np.dot(np.array(calculated_points[key]), rotation_matrix).tolist()

    screen.fill(black)
    
    # Project and draw the edges of the mesh
    projected_points = {i: project(v, camera_pos, focal_length) for i, v in enumerate(current_vertices)}
    
    for edge in current_edges:
        p1 = projected_points.get(edge[0])
        p2 = projected_points.get(edge[1])
        if p1 is not None and p2 is not None:
            pygame.draw.line(screen, white, p1, p2, 1)

    # --- Draw points based on the current step ---
    if step == 1:
        for p in calculated_points['edge']:
            proj_p = project(p, camera_pos, focal_length)
            if proj_p:
                pygame.draw.circle(screen, blue, proj_p, 3)
        
    elif step == 2:
        for p in calculated_points['vertex']:
            proj_p = project(p, camera_pos, focal_length)
            if proj_p:
                pygame.draw.circle(screen, red, proj_p, 5)
        

    pygame.display.flip()
    clock.tick(60)

pygame.quit()