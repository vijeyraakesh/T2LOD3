import xml.etree.ElementTree as ET
import xml.dom.minidom as minidom
import os
import numpy as np
import shutil

# 1. STRICT CityGML 1.0 Namespaces
NS = {
    'core': "http://www.opengis.net/citygml/1.0",
    'bldg': "http://www.opengis.net/citygml/building/1.0",
    'app': "http://www.opengis.net/citygml/appearance/1.0",
    'gml': "http://www.opengis.net/gml",
    'xsi': "http://www.w3.org/2001/XMLSchema-instance"
}
for prefix, uri in NS.items():
    ET.register_namespace(prefix, uri)

def parse_raw_obj(filepath):
    """Native OBJ parser to bypass trimesh bugs and guarantee extraction."""
    vertices, uvs, faces = [], [], []
    if not os.path.exists(filepath):
        return None, None, None

    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if not parts: continue
            
            if parts[0] == 'v':
                vertices.append([float(parts[1]), float(parts[2]), float(parts[3])])
            elif parts[0] == 'vt':
                uvs.append([float(parts[1]), float(parts[2])])
            elif parts[0] == 'f':
                face_data = []
                for p in parts[1:]:
                    vals = p.split('/')
                    v_idx = int(vals[0]) - 1
                    uv_idx = int(vals[1]) - 1 if len(vals) > 1 and vals[1] != '' else -1
                    face_data.append((v_idx, uv_idx))
                faces.append(face_data)
                
    return np.array(vertices), np.array(uvs) if uvs else None, faces

def _add_openings(surface_node, openings, prefix, reverse_normals):
    """Add bldg:opening/bldg:Window (or Door) features to a WallSurface.

    Each opening is a flat polygon on the wall plane (from project_openings_to_wall
    -> <id>_<wall>_openings.json), added as a semantic LoD3 opening with its own
    lod3MultiSurface. Returns [(poly_id, ring_id, closed_uv)] so the caller can
    texture them with the same wall texture (the openings' UVs index the same
    facade image). Coplanar with the wall (no hole is cut in the wall polygon):
    the rough/overlapping detections would otherwise form invalid interior rings.
    """
    tex_polys = []
    cls = openings.get("class", "window").lower()
    elem = "Window" if cls == "window" else "Door"
    for i, op in enumerate(openings.get("openings", [])):
        ring = [list(p) for p in op["ring"]]
        uv = [list(p) for p in op.get("uv", [])]
        if len(ring) < 3:
            continue
        if reverse_normals:
            ring.reverse()
            uv.reverse()
        poly_id = f"{prefix}_Opening_Poly_{i}"
        ring_id = f"{prefix}_Opening_Ring_{i}"
        opening = ET.SubElement(surface_node, "{%s}opening" % NS['bldg'])
        win = ET.SubElement(opening, "{%s}%s" % (NS['bldg'], elem),
                            attrib={"{%s}id" % NS['gml']: f"{prefix}_{elem}_{i}"})
        oms = ET.SubElement(win, "{%s}lod3MultiSurface" % NS['bldg'])
        gml_oms = ET.SubElement(oms, "{%s}MultiSurface" % NS['gml'],
                                attrib={"{%s}id" % NS['gml']: f"{prefix}_Opening_MS_{i}"})
        sm = ET.SubElement(gml_oms, "{%s}surfaceMember" % NS['gml'])
        polygon = ET.SubElement(sm, "{%s}Polygon" % NS['gml'],
                                attrib={"{%s}id" % NS['gml']: poly_id})
        exterior = ET.SubElement(polygon, "{%s}exterior" % NS['gml'])
        lr = ET.SubElement(exterior, "{%s}LinearRing" % NS['gml'],
                           attrib={"{%s}id" % NS['gml']: ring_id})
        pos = ET.SubElement(lr, "{%s}posList" % NS['gml'], attrib={"srsDimension": "3"})
        closed = ring + [ring[0]]
        pos.text = " ".join(f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}" for v in closed)
        if uv and len(uv) == len(ring):
            tex_polys.append((poly_id, [(ring_id, uv + [uv[0]])]))
    print(f"  Added {len(tex_polys)} {cls} opening(s) to {prefix}Surface.")
    return tex_polys


def append_surface_to_building(building_node, mesh_path, surface_type, prefix, reverse_normals=False, clean_uv_bleed=False, openings=None):
    vertices, uvs, faces = parse_raw_obj(mesh_path)

    if vertices is None or len(faces) == 0:
        print(f"Warning: {surface_type} is empty or missing ({mesh_path}). Skipping.")
        return []

    print(f"Processing {surface_type}: {len(faces)} faces found.")

    # --- UV BLEED-THROUGH FILTER (Shoelace Formula) ---
    face_uv_areas = []
    if clean_uv_bleed and uvs is not None:
        for face in faces:
            f_uvs = [uvs[idx[1]] for idx in face] if face[0][1] != -1 else None
            if f_uvs and len(f_uvs) >= 3:
                area = 0.0
                n = len(f_uvs)
                for i in range(n):
                    j = (i + 1) % n
                    # Calculate signed mathematical area of the texture mapping
                    area += (f_uvs[i][0] * f_uvs[j][1]) - (f_uvs[j][0] * f_uvs[i][1])
                face_uv_areas.append(0.5 * area)
            else:
                face_uv_areas.append(0.0)
                
        # Find the dominant facade (the one with the largest texture spread)
        max_abs_area = max([abs(a) for a in face_uv_areas]) if face_uv_areas else 0
        area_threshold = max_abs_area * 0.05 # Cull anything with less than 5% UV area (sides)
        
        pos_sum = sum([a for a in face_uv_areas if a > area_threshold])
        neg_sum = sum([abs(a) for a in face_uv_areas if a < -area_threshold])
        dominant_sign = -1 if pos_sum >= neg_sum else 1
    else:
        face_uv_areas = [0.0] * len(faces)
        area_threshold = 0.0
        dominant_sign = 1

    # --- XML Generation ---
    bounded_by = ET.SubElement(building_node, "{%s}boundedBy" % NS['bldg'])
    surface = ET.SubElement(bounded_by, "{%s}%s" % (NS['bldg'], surface_type), attrib={"{%s}id" % NS['gml']: f"{prefix}_Surf_1"})
    multi_surface = ET.SubElement(surface, "{%s}lod3MultiSurface" % NS['bldg'])
    gml_ms = ET.SubElement(multi_surface, "{%s}MultiSurface" % NS['gml'], attrib={"{%s}id" % NS['gml']: f"{prefix}_MS_1"})
    
    polygon_data = []
    
    for i, face in enumerate(faces):
        poly_id = f"{prefix}_Poly_{i}"
        ring_id = f"{prefix}_Ring_{i}"
        
        surface_member = ET.SubElement(gml_ms, "{%s}surfaceMember" % NS['gml'])
        polygon = ET.SubElement(surface_member, "{%s}Polygon" % NS['gml'], attrib={"{%s}id" % NS['gml']: poly_id})
        exterior = ET.SubElement(polygon, "{%s}exterior" % NS['gml'])
        linear_ring = ET.SubElement(exterior, "{%s}LinearRing" % NS['gml'], attrib={"{%s}id" % NS['gml']: ring_id})
        pos_list = ET.SubElement(linear_ring, "{%s}posList" % NS['gml'], attrib={"srsDimension": "3"})
        
        face_vertices = [vertices[idx[0]] for idx in face]
        face_uvs = [uvs[idx[1]] for idx in face] if uvs is not None and face[0][1] != -1 else None
        
        # Apply the filter to strip textures from sides and back
        if clean_uv_bleed and face_uvs is not None:
            area = face_uv_areas[i]
            if abs(area) < area_threshold or (area * dominant_sign) < 0:
                face_uvs = None 
        
        if reverse_normals:
            face_vertices.reverse()
            if face_uvs is not None:
                face_uvs.reverse()
                
        face_vertices.append(face_vertices[0])
        pos_string = " ".join([f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}" for v in face_vertices])
        pos_list.text = pos_string
        
        if face_uvs is not None:
            face_uvs.append(face_uvs[0])
            polygon_data.append((poly_id, [(ring_id, face_uvs)]))

    if openings:
        polygon_data += _add_openings(surface, openings, prefix, reverse_normals)

    return polygon_data

def _signed_area_uz(ring, base0, t):
    """Signed area of a ring projected onto the wall's (u,z) plane (u = along t)."""
    pts = [((P[0] - base0[0]) * t[0] + (P[1] - base0[1]) * t[1], P[2]) for P in ring]
    a = 0.0
    for i in range(len(pts)):
        j = (i + 1) % len(pts)
        a += pts[i][0] * pts[j][1] - pts[j][0] * pts[i][1]
    return 0.5 * a


def append_wall_with_holes(building_node, wall_obj, openings, prefix="Wall", reverse_normals=True):
    """Emit the WallSurface with the openings CUT AS INTERIOR-RING HOLES (like the
    reference DEBY_LOD3 GML), instead of coplanar surfaces. The textured FRONT wall
    (faces carrying UVs) collapses to ONE gml:Polygon: exterior = its reconstructed
    outline ring, interiors = the (disjoint, regularised) window rectangles. Each
    window also gets a bldg:opening/bldg:Window surface filling its hole. The
    untextured remainder faces (side/back walls) stay as plain triangles.

    Requires the openings to be DISJOINT (project_openings_to_wall --regularize
    merges overlaps). Returns unified texture data [(poly_id, [(ring_id, uv), ...])].
    """
    from collections import defaultdict
    vertices, uvs, faces = parse_raw_obj(wall_obj)
    if vertices is None or len(faces) == 0:
        print(f"Warning: wall empty ({wall_obj}).")
        return []
    front = [f for f in faces if f[0][1] != -1]
    remainder = [f for f in faces if f[0][1] == -1]
    print(f"Processing WallSurface (holes): {len(faces)} faces "
          f"({len(front)} textured front, {len(remainder)} remainder).")

    # reconstruct the front wall's outer boundary from its triangle soup
    v2vt = {}
    for f in front:
        for (vi, ti) in f:
            v2vt[vi] = ti
    ec = defaultdict(int)
    for f in front:
        vids = [idx[0] for idx in f]
        for k in range(len(vids)):
            aa, bb = vids[k], vids[(k + 1) % len(vids)]
            ec[(min(aa, bb), max(aa, bb))] += 1
    boundary = [e for e, c in ec.items() if c == 1]
    adj = defaultdict(list)
    for (aa, bb) in boundary:
        adj[aa].append(bb)
        adj[bb].append(aa)
    ring_v, prev, cur, start = [], None, boundary[0][0], boundary[0][0]
    for _ in range(len(boundary) + 2):
        ring_v.append(cur)
        nxts = [x for x in adj[cur] if x != prev]
        if not nxts:
            break
        prev, cur = cur, nxts[0]
        if cur == start:
            break
    if len(ring_v) != len(boundary):        # not a single clean loop -> bail
        print("  boundary not a single loop; falling back to coplanar openings.")
        return append_surface_to_building(building_node, wall_obj, "WallSurface",
                                          prefix, reverse_normals=reverse_normals,
                                          openings=openings)

    ext_ring = [list(vertices[vi]) for vi in ring_v]
    ext_uv = [list(uvs[v2vt[vi]]) for vi in ring_v]

    (e0, n0), (e1, n1) = openings["base_poly"]
    t = np.array([e1 - e0, n1 - n0], float)
    t /= (np.linalg.norm(t) + 1e-9)
    base0 = np.array([e0, n0])

    if _signed_area_uz(ext_ring, base0, t) < 0:          # orient exterior CCW
        ext_ring.reverse(); ext_uv.reverse()
    if reverse_normals:
        ext_ring.reverse(); ext_uv.reverse()
    ext_pos = _signed_area_uz(ext_ring, base0, t) > 0

    interiors = []                                        # (ring3d, uv) per hole
    for op in openings.get("openings", []):
        r = [list(p) for p in op["ring"]]
        u = [list(p) for p in op.get("uv", [])]
        if len(r) < 3:
            continue
        if (_signed_area_uz(r, base0, t) > 0) == ext_pos:  # holes wind OPPOSITE
            r.reverse(); u.reverse()
        interiors.append((r, u))

    # --- XML: WallSurface / lod3MultiSurface ---
    bounded_by = ET.SubElement(building_node, "{%s}boundedBy" % NS['bldg'])
    surface = ET.SubElement(bounded_by, "{%s}WallSurface" % NS['bldg'],
                            attrib={"{%s}id" % NS['gml']: f"{prefix}_Surf_1"})
    ms = ET.SubElement(surface, "{%s}lod3MultiSurface" % NS['bldg'])
    gml_ms = ET.SubElement(ms, "{%s}MultiSurface" % NS['gml'],
                           attrib={"{%s}id" % NS['gml']: f"{prefix}_MS_1"})

    def _ring(parent, ring_id, pts3d):
        lr = ET.SubElement(parent, "{%s}LinearRing" % NS['gml'],
                           attrib={"{%s}id" % NS['gml']: ring_id})
        pl = ET.SubElement(lr, "{%s}posList" % NS['gml'], attrib={"srsDimension": "3"})
        closed = pts3d + [pts3d[0]]
        pl.text = " ".join(f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}" for v in closed)

    poly_id = f"{prefix}_Front_Poly"
    ext_ring_id = f"{prefix}_Front_ExtRing"
    sm = ET.SubElement(gml_ms, "{%s}surfaceMember" % NS['gml'])
    polygon = ET.SubElement(sm, "{%s}Polygon" % NS['gml'],
                            attrib={"{%s}id" % NS['gml']: poly_id})
    exterior = ET.SubElement(polygon, "{%s}exterior" % NS['gml'])
    _ring(exterior, ext_ring_id, ext_ring)
    rings_tex = [(ext_ring_id, ext_uv + [ext_uv[0]])]
    for k, (r, u) in enumerate(interiors):
        interior = ET.SubElement(polygon, "{%s}interior" % NS['gml'])
        rid = f"{prefix}_Front_IntRing_{k}"
        _ring(interior, rid, r)
        if u and len(u) == len(r):
            rings_tex.append((rid, u + [u[0]]))
    polygon_data = [(poly_id, rings_tex)]

    for i, f in enumerate(remainder):                    # side/back walls, untextured
        fv = [list(vertices[idx[0]]) for idx in f]
        if reverse_normals:
            fv.reverse()
        sm = ET.SubElement(gml_ms, "{%s}surfaceMember" % NS['gml'])
        pg = ET.SubElement(sm, "{%s}Polygon" % NS['gml'],
                           attrib={"{%s}id" % NS['gml']: f"{prefix}_Rem_Poly_{i}"})
        ex = ET.SubElement(pg, "{%s}exterior" % NS['gml'])
        _ring(ex, f"{prefix}_Rem_Ring_{i}", fv)

    polygon_data += _add_openings(surface, openings, prefix, reverse_normals)
    print(f"  Cut {len(interiors)} hole(s) into the front wall polygon.")
    return polygon_data


def create_citygml(wall_obj, wall_texture, roof_obj, ground_obj, output_path,
                   clean_uv_bleed=False, openings=None, cut_holes=False):
    """clean_uv_bleed: legacy filter for stage-06 raycast meshes where side/back
    faces carry stray UVs. The flat pipeline (run_3D_texturing_flat --only_provided)
    already textures ONLY the front wall, so no cleaning is needed (and the old
    filter's sign convention strips the flat quad) -> default OFF."""
    root = ET.Element("{%s}CityModel" % NS['core'], attrib={
        "{%s}schemaLocation" % NS['xsi']: 
        "http://www.opengis.net/citygml/1.0 http://schemas.opengis.net/citygml/1.0.0/cityGMLBase.xsd "
        "http://www.opengis.net/citygml/building/1.0 http://schemas.opengis.net/citygml/building/1.0.0/building.xsd "
        "http://www.opengis.net/citygml/appearance/1.0 http://schemas.opengis.net/citygml/appearance/1.0.0/appearance.xsd"
    })
    
    city_obj_member = ET.SubElement(root, "{%s}cityObjectMember" % NS['core'])
    building = ET.SubElement(city_obj_member, "{%s}Building" % NS['bldg'], attrib={
        "{%s}id" % NS['gml']: "Building_LoD3_001",
        "srsName": "EPSG:25832"
    })
    
    append_surface_to_building(building, ground_obj, "GroundSurface", "Ground")
    append_surface_to_building(building, roof_obj, "RoofSurface", "Roof")
    
    if openings and cut_holes:
        wall_polys = append_wall_with_holes(building, wall_obj, openings, "Wall", reverse_normals=True)
    else:
        wall_polys = append_surface_to_building(building, wall_obj, "WallSurface", "Wall", reverse_normals=True, clean_uv_bleed=clean_uv_bleed, openings=openings)
    
    # 3. Handle Textures (Appearance Module)
    if wall_polys:
        print(f"Mapping UV coordinates for {len(wall_polys)} strictly front-facing textured wall polygons...")
        
        shutil.copy(wall_texture, os.path.join(os.path.dirname(output_path), os.path.basename(wall_texture)))
        
        app_member = ET.SubElement(root, "{%s}appearanceMember" % NS['core']) 
        appearance = ET.SubElement(app_member, "{%s}Appearance" % NS['app'], attrib={"{%s}id" % NS['gml']: "app_default_1"})
        theme = ET.SubElement(appearance, "{%s}theme" % NS['app'])
        theme.text = "default"
        
        surface_data = ET.SubElement(appearance, "{%s}surfaceDataMember" % NS['app'])
        param_texture = ET.SubElement(surface_data, "{%s}ParameterizedTexture" % NS['app'], attrib={"{%s}id" % NS['gml']: "tex_wall_1"})
        
        mime_type = ET.SubElement(param_texture, "{%s}mimeType" % NS['app'])
        _ext = os.path.splitext(wall_texture)[1].lower()
        mime_type.text = "image/jpeg" if _ext in (".jpg", ".jpeg") else "image/png"
        
        image_uri = ET.SubElement(param_texture, "{%s}imageURI" % NS['app'])
        image_uri.text = os.path.basename(wall_texture)
        
        for poly_id, rings in wall_polys:
            target = ET.SubElement(param_texture, "{%s}target" % NS['app'], attrib={"uri": f"#{poly_id}"})
            tex_coord_list = ET.SubElement(target, "{%s}TexCoordList" % NS['app'])
            for ring_id, uvs in rings:
                tex_coords = ET.SubElement(tex_coord_list, "{%s}textureCoordinates" % NS['app'], attrib={"ring": f"#{ring_id}"})
                tex_coords.text = " ".join([f"{uv[0]:.5f} {uv[1]:.5f}" for uv in uvs])

    print("Formatting XML...")
    xml_string = ET.tostring(root, encoding='utf-8')
    parsed_xml = minidom.parseString(xml_string)
    pretty_xml = parsed_xml.toprettyxml(indent="  ")
    pretty_xml = '\n'.join([line for line in pretty_xml.split('\n') if line.strip()])

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(pretty_xml)
        
    print(f"CityGML 1.0 LoD3 successfully exported to: {output_path}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(
        description="Combine a textured wall OBJ + roof + ground into CityGML LoD3.")
    ap.add_argument("--wall_obj", required=True,
                    help="flat textured wall mesh (front wall textured, rest plain)")
    ap.add_argument("--wall_tex", required=True, help="front wall texture image")
    ap.add_argument("--roof_obj", required=True)
    ap.add_argument("--ground_obj", required=True)
    ap.add_argument("--out", required=True, help="output .gml path")
    ap.add_argument("--clean_uv_bleed", action="store_true",
                    help="legacy filter for stage-06 meshes; leave off for the "
                         "flat --only_provided wall_obj.")
    ap.add_argument("--openings", default=None,
                    help="<id>_<wall>_openings.json from project_openings_to_wall.py; "
                         "adds bldg:Window/Door LoD3 openings to the WallSurface.")
    ap.add_argument("--cut_holes", action="store_true",
                    help="cut the openings as interior-ring HOLES in the front wall "
                         "polygon (like the reference LoD3 GML) instead of coplanar "
                         "surfaces. Needs disjoint openings (--regularize).")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    openings = None
    if a.openings:
        import json
        with open(a.openings) as fh:
            openings = json.load(fh)
    create_citygml(a.wall_obj, a.wall_tex, a.roof_obj, a.ground_obj, a.out,
                   clean_uv_bleed=a.clean_uv_bleed, openings=openings, cut_holes=a.cut_holes)