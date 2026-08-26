#!/usr/bin/env python3
"""
CityGML Splitter Utility
=======================
This script parses a large CityGML tile containing multiple buildings, extracts 
each individual building, wraps it in a valid CityGML header (CityModel), and 
saves it as an isolated single-building .gml file.

It supports both CityGML 1.0 and 2.0 namespace schemas dynamically.
It also handles case-insensitive filename collisions (common on Windows filesystems)
by appending a numeric suffix, ensuring no data loss.
"""

import os
import copy
import xml.etree.ElementTree as ET

# Robust namespace mappings for CityGML 1.0 and 2.0 schemas
NAMESPACES_1_0 = {
    'core': "http://www.opengis.net/citygml/1.0",
    'bldg': "http://www.opengis.net/citygml/building/1.0",
    'gml': "http://www.opengis.net/gml",
    'xAL': "urn:oasis:names:tc:ciq:xsdschema:xAL:2.0",
    'app': "http://www.opengis.net/citygml/appearance/1.0",
    'grp': "http://www.opengis.net/citygml/cityobjectgroup/1.0",
    'gen': "http://www.opengis.net/citygml/generics/1.0",
    'xlink': "http://www.w3.org/1999/xlink",
    'xsi': "http://www.w3.org/2001/XMLSchema-instance"
}

NAMESPACES_2_0 = {
    'core': "http://www.opengis.net/citygml/2.0",
    'bldg': "http://www.opengis.net/citygml/building/2.0",
    'gml': "http://www.opengis.net/gml",
    'xAL': "urn:oasis:names:tc:ciq:xsdschema:xAL:2.0",
    'app': "http://www.opengis.net/citygml/appearance/2.0",
    'grp': "http://www.opengis.net/citygml/cityobjectgroup/2.0",
    'gen': "http://www.opengis.net/citygml/generics/2.0",
    'xlink': "http://www.w3.org/1999/xlink",
    'xsi': "http://www.w3.org/2001/XMLSchema-instance"
}


def sanitize_filename(name: str) -> str:
    """
    Sanitize the building ID to prevent invalid filename characters on Windows/Linux.
    """
    invalid_chars = '<>:"/\\|?*'
    for c in invalid_chars:
        name = name.replace(c, '_')
    return name


def split_citygml(input_file: str, output_dir: str) -> None:
    """
    Parses a CityGML tile and splits each building into its own valid CityGML file.
    
    Args:
        input_file: Path to the input CityGML file (.gml).
        output_dir: Directory where the split building files will be saved.
    """
    if not os.path.exists(input_file):
        raise FileNotFoundError(f"Input file not found: {input_file}")

    print(f"Loading and parsing CityGML file: {input_file}")
    tree = ET.parse(input_file)
    root = tree.getroot()
    
    # Detect the namespace version used in the input CityGML
    root_tag = root.tag
    core_ns = "http://www.opengis.net/citygml/1.0"  # Default fallback
    version = "1.0"
    
    if root_tag.startswith('{'):
        detected_ns = root_tag.split('}', 1)[0][1:]
        if "2.0" in detected_ns:
            core_ns = "http://www.opengis.net/citygml/2.0"
            version = "2.0"
        elif "1.0" in detected_ns:
            core_ns = "http://www.opengis.net/citygml/1.0"
            version = "1.0"
        else:
            core_ns = detected_ns
            version = "2.0" if "2.0" in core_ns else "1.0"

    print(f"Detected CityGML version {version} (core namespace: {core_ns})")
    
    # Select corresponding target namespace dictionary
    target_namespaces = NAMESPACES_2_0 if version == "2.0" else NAMESPACES_1_0
    
    # Register namespaces with ElementTree globally for pretty prefixes in output
    for prefix, uri in target_namespaces.items():
        ET.register_namespace(prefix, uri)

    # Find all core:cityObjectMember elements using wildcard namespace matching (namespace agnostic)
    members = root.findall('.//{*}cityObjectMember')
    print(f"Found {len(members)} total cityObjectMember elements in the document.")

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    extracted_count = 0
    skipped_count = 0
    collision_count = 0
    
    # Keep track of lowercased filenames to handle case-insensitive filesystem collisions (Windows)
    seen_filenames_lower = set()

    for i, member in enumerate(members, start=1):
        # Look for a building inside the member
        building = member.find('.//{*}Building')
        if building is None:
            # Not a building member, skip it
            continue

        # Extract gml:id attribute
        gml_id = building.get('{http://www.opengis.net/gml}id')
        if not gml_id:
            print(f"[{i}/{len(members)}] Warning: Found building without a gml:id. Skipping.")
            skipped_count += 1
            continue

        # Create a deep copy of the member node to avoid modifying the original tree
        member_copy = copy.deepcopy(member)

        # Create a new core:CityModel root element
        new_root = ET.Element(f"{{{core_ns}}}CityModel")

        # Scan the copied subtree to find all namespaces actually used
        used_uris = {core_ns}
        for elem in member_copy.iter():
            if elem.tag.startswith('{'):
                used_uris.add(elem.tag.split('}', 1)[0][1:])
            for attr in elem.attrib:
                if attr.startswith('{'):
                    used_uris.add(attr.split('}', 1)[0][1:])

        # Manually declare namespaces on the root element ONLY if they are NOT
        # already automatically declared by ElementTree (i.e. not in used_uris)
        for prefix, uri in target_namespaces.items():
            if uri not in used_uris:
                new_root.set(f"xmlns:{prefix}", uri)

        # Append the copied member node
        new_root.append(member_copy)

        # Determine output filename and resolve case-insensitive collisions
        sanitized_id = sanitize_filename(gml_id)
        base_name = f"building_{sanitized_id}"
        extension = ".gml"
        
        output_file_name = f"{base_name}{extension}"
        file_name_lower = output_file_name.lower()
        
        if file_name_lower in seen_filenames_lower:
            collision_count += 1
            suffix_idx = 1
            while True:
                candidate_name = f"{base_name}_{suffix_idx}{extension}"
                candidate_lower = candidate_name.lower()
                if candidate_lower not in seen_filenames_lower:
                    output_file_name = candidate_name
                    file_name_lower = candidate_lower
                    break
                suffix_idx += 1
                
        seen_filenames_lower.add(file_name_lower)
        output_path = os.path.join(output_dir, output_file_name)

        new_tree = ET.ElementTree(new_root)
        new_tree.write(output_path, encoding='utf-8', xml_declaration=True)
        extracted_count += 1

        if extracted_count % 50 == 0 or extracted_count == 1:
            print(f"Progress: Extracted {extracted_count} buildings...")

    print("\nSplitting Process Completed:")
    print(f" - Successfully extracted buildings: {extracted_count}")
    print(f" - Skipped buildings (missing ID/non-building): {skipped_count}")
    print(f" - Case-insensitive filename collisions resolved: {collision_count}")
    print(f" - Output directory: {output_dir}")


if __name__ == '__main__':
    input_file_path = os.path.join("data", "hamburg_input", "6532.gml")
    output_directory = os.path.join("data", "hamburg_input", "6532_split_buildings")
    
    print("==========================================")
    print("Starting CityGML Building Splitting Utility")
    print("==========================================")
    
    try:
        split_citygml(input_file_path, output_directory)
    except Exception as e:
        print(f"Error occurred during execution: {e}")
