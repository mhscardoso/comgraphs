import pygame
import numpy as np

# --- Pygame Initialization ---
pygame.init()
screen_width, screen_height = 800, 600
screen = pygame.display.set_mode((screen_width, screen_height))
pygame.display.set_caption("3D Catmull-Clark Subdivision")
white = (255, 255, 255)
black = (0, 0, 0)
clock = pygame.time.Clock()

# --- 3D Geometry ---
# A simple cube centered at the origin
vertices = np.array([
    [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],  # Front face
    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]     # Back face
], dtype=float) * 100

faces = [
    [0, 1, 2, 3],  # Front face
    [1, 5, 6, 2],  # Right face
    [5, 4, 7, 6],  # Back face
    [4, 0, 3, 7],  # Left face
    [3, 2, 6, 7],  # Top face
    [4, 5, 1, 0]   # Bottom face
]

# All edges of the cube
edges = [
    [0, 1], [1, 2], [2, 3], [3, 0],
    [4, 5], [5, 6], [6, 7], [7, 4],
    [0, 4], [1, 5], [2, 6], [3, 7]
]

# --- 3D to 2D Projection ---
def project(vertex, camera_pos, focal_length):
    """
    Performs a simple perspective projection of a 3D vertex to 2D screen coordinates.
    """
    x, y, z = vertex - camera_pos
    if z <= 0:  # Avoid division by zero and points behind the camera
        return None
    
    scale_x = focal_length / z
    scale_y = focal_length / z
    
    x_proj = x * scale_x + screen_width // 2
    y_proj = -y * scale_y + screen_height // 2
    
    return [x_proj, y_proj]

# --- Catmull-Clark Subdivision Algorithm (Corrected) ---
def subdivide_catmull_clark(vertices, faces, edges):
    """
    Applies one step of the Catmull-Clark subdivision algorithm to a 3D mesh.
    """
    # Create dictionaries for faster lookup
    edge_to_faces = {}
    for face_idx, face in enumerate(faces):
        for i in range(len(face)):
            v1, v2 = face[i], face[(i + 1) % len(face)]
            edge = tuple(sorted((v1, v2)))
            if edge not in edge_to_faces:
                edge_to_faces[edge] = []
            edge_to_faces[edge].append(face_idx)
    
    # --- 1. Compute Face Points ---
    face_points = [np.mean([vertices[v] for v in face], axis=0) for face in faces]
    
    # --- 2. Compute Edge Points ---
    edge_points = []
    old_to_new_edge_map = {}
    
    for i, edge in enumerate(edges):
        v1_idx, v2_idx = edge
        v1, v2 = vertices[v1_idx], vertices[v2_idx]
        
        adj_faces = edge_to_faces.get(tuple(sorted(edge)), [])
        
        if len(adj_faces) == 2:
            f1, f2 = face_points[adj_faces[0]], face_points[adj_faces[1]]
            edge_point = (v1 + v2 + f1 + f2) / 4.0
        else: # Boundary edge
            edge_point = (v1 + v2) / 2.0
            
        edge_points.append(edge_point)
        old_to_new_edge_map[tuple(sorted(edge))] = len(face_points) + i
        
    # --- 3. Adjust Old Vertex Points ---
    vertex_points = []
    old_to_new_vertex_map = {}
    for i, v in enumerate(vertices):
        adj_faces_indices = [j for j, f in enumerate(faces) if i in f]
        n = len(adj_faces_indices)
        
        avg_face_point = np.zeros(3)
        if n > 0:
            avg_face_point = np.mean([face_points[j] for j in adj_faces_indices], axis=0)
        
        avg_edge_midpoint = np.zeros(3)
        adj_edges = [edge for edge in edges if i in edge]
        if len(adj_edges) > 0:
            avg_edge_midpoint = np.mean([np.mean([vertices[e[0]], vertices[e[1]]], axis=0) for e in adj_edges], axis=0)
            
        new_v = (avg_face_point + 2 * avg_edge_midpoint + (n - 3) * v) / n if n > 0 else v
        vertex_points.append(new_v)
        old_to_new_vertex_map[i] = len(face_points) + len(edge_points) + i
    
    new_vertices = face_points + edge_points + vertex_points
    
    # --- 4. Create new faces from new points ---
    new_faces = []
    for face_idx, face in enumerate(faces):
        face_p_idx = face_idx
        for i in range(len(face)):
            v_idx = face[i]
            next_v_idx = face[(i + 1) % len(face)]
            
            v_p_idx = old_to_new_vertex_map[v_idx]
            next_v_p_idx = old_to_new_vertex_map[next_v_idx]
            
            edge1_p_idx = old_to_new_edge_map[tuple(sorted([v_idx, next_v_idx]))]
            
            # The edge point between next_v_idx and the vertex point after it
            edge2_p_idx = old_to_new_edge_map[tuple(sorted([next_v_idx, face[(i + 2) % len(face)]]))]
            
            # New quad face: [Face Point, Edge Point 1, Vertex Point, Edge Point 2]
            new_f = [face_p_idx, edge1_p_idx, next_v_p_idx, edge2_p_idx]
            new_faces.append(new_f)

    # --- 5. Rebuild new edges from new faces (Corrected) ---
    new_edges = set()
    for face in new_faces:
        for i in range(len(face)):
            v1_idx, v2_idx = face[i], face[(i + 1) % len(face)]
            new_edges.add(tuple(sorted((v1_idx, v2_idx))))
    
    return np.array(new_vertices), new_faces, [list(e) for e in new_edges]

# --- Main Game Loop ---
running = True
subdivision_level = 0
max_subdivisions = 5
current_vertices = vertices.copy()
current_faces = faces.copy()
current_edges = edges.copy()
camera_pos = np.array([0, 0, -500], dtype=float)
focal_length = 400

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        if event.type == pygame.KEYDOWN:
            if event.key == pygame.K_SPACE and subdivision_level < max_subdivisions:
                current_vertices, current_faces, current_edges = subdivide_catmull_clark(current_vertices, current_faces, current_edges)
                subdivision_level += 1
                print(f"Subdivision Level: {subdivision_level}")
            elif event.key == pygame.K_r: # Reset
                subdivision_level = 0
                current_vertices = vertices.copy()
                current_faces = faces.copy()
                current_edges = edges.copy()
                print("Mesh Reset.")

    # Simple rotation for visualization
    rotation_speed = 0.01
    rotation_matrix = np.array([
        [np.cos(rotation_speed), 0, np.sin(rotation_speed)],
        [0, 1, 0],
        [-np.sin(rotation_speed), 0, np.cos(rotation_speed)]
    ])
    current_vertices = np.dot(current_vertices, rotation_matrix)

    screen.fill(black)
    
    projected_points = {i: project(v, camera_pos, focal_length) for i, v in enumerate(current_vertices)}
    
    for edge in current_edges:
        p1 = projected_points.get(edge[0])
        p2 = projected_points.get(edge[1])
        if p1 is not None and p2 is not None:
            pygame.draw.line(screen, white, p1, p2, 1)

    pygame.display.flip()
    clock.tick(60)

pygame.quit()