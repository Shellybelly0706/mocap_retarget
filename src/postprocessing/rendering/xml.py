from pathlib import Path
import xml.etree.ElementTree as ET

def _expanded_xml(path):
    """Resolve includes and asset files without depending on the launch cwd."""
    path = Path(path).resolve()
    root = ET.parse(path).getroot()
    for element in root.iter():
        if element.tag in {"mesh", "texture"} and "file" in element.attrib:
            element.set("file", str((path.parent / element.attrib["file"]).resolve()))
    def expand(parent):
        for child in list(parent):
            if child.tag == "include":
                included = _expanded_xml(path.parent / child.attrib['file'])
                index = list(parent).index(child)
                parent.remove(child)
                for item in list(included):
                    parent.insert(index, item)
                    index += 1
            else:
                expand(child)
    expand(root)
    return root


