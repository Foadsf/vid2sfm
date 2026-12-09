# SPDX-License-Identifier: Apache-2.0
"""Read a STEP file back with OpenCascade and report faces / triangulated faces / bounding box."""

import sys


def step_stats(path: str) -> dict:
    from OCP.Bnd import Bnd_Box
    from OCP.BRep import BRep_Tool
    from OCP.BRepBndLib import BRepBndLib
    from OCP.IFSelect import IFSelect_RetDone
    from OCP.STEPControl import STEPControl_Reader
    from OCP.TopAbs import TopAbs_FACE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopLoc import TopLoc_Location
    from OCP.TopoDS import TopoDS

    r = STEPControl_Reader()
    if r.ReadFile(path) != IFSelect_RetDone:
        return {"ok": False}
    r.TransferRoots()
    shape = r.OneShape()
    faces, tris = 0, 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    to_face = getattr(TopoDS, "Face_s", None) or TopoDS.Face
    while exp.More():
        f = to_face(exp.Current())
        faces += 1
        t = BRep_Tool.Triangulation_s(f, TopLoc_Location())
        if t is not None:
            tris += t.NbTriangles()
        exp.Next()
    box = Bnd_Box()
    BRepBndLib.Add_s(shape, box, False)
    bb = []
    if not box.IsVoid():
        lo, hi = box.CornerMin(), box.CornerMax()
        bb = [lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z()]
    return {"ok": True, "faces": faces, "triangles": tris, "bbox": bb}


if __name__ == "__main__":
    print(step_stats(sys.argv[1]))
