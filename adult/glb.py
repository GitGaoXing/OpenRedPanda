"""Writes .glb files (glTF 2.0) without Blender: what game.py needs of the format."""
import json
import struct
import numpy as np

KIND = {('f', 4): 5126, ('u', 2): 5123, ('u', 1): 5121, ('u', 4): 5125, ('i', 2): 5122, ('i', 1): 5120}


class Glb:
    def __init__(self, maker):
        self.parts, self.at = [], 0
        self.j = dict(asset=dict(version='2.0', generator=maker), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], accessors=[], bufferViews=[], images=[], textures=[],
                      samplers=[dict(magFilter=9729, minFilter=9987, wrapS=33071, wrapT=33071)], skins=[], animations=[], extensionsUsed=[])

    def view(self, b, target=None):
        gap = -self.at % 4
        self.parts.append(b'\0'*gap+b)
        self.j['bufferViews'].append(dict(buffer=0, byteOffset=self.at+gap, byteLength=len(b), **({'target': target} if target else {})))
        self.at += gap+len(b)
        return len(self.j['bufferViews'])-1

    def add(self, a, norm=False, index=False, bounds=False, plain=False):
        """An array as an accessor. `plain`: not for the graphics chip (times, turns, matrices)."""
        a = np.ascontiguousarray(a)
        n = a.shape[1] if a.ndim == 2 else 1
        k = dict(bufferView=self.view(a.tobytes(), None if plain else 34963 if index else 34962), componentType=KIND[a.dtype.kind, a.dtype.itemsize], count=len(a), type={1: 'SCALAR', 2: 'VEC2', 3: 'VEC3', 4: 'VEC4', 16: 'MAT4'}[n])
        if norm:
            k['normalized'] = True
        if bounds:
            b = a.reshape(len(a), -1)
            k['min'], k['max'] = [float(x) for x in b.min(0)], [float(x) for x in b.max(0)]
        self.j['accessors'].append(k)
        return len(self.j['accessors'])-1

    def image(self, b, mime, name):
        self.j['images'].append(dict(bufferView=self.view(b), mimeType=mime, name=name))
        self.j['textures'].append(dict(sampler=0, source=len(self.j['images'])-1, name=name))
        return len(self.j['textures'])-1

    def put(self, kind, **k):
        self.j[kind].append(k)
        return len(self.j[kind])-1

    def save(self, path):
        for k in [k for k, v in self.j.items() if v == []]:
            del self.j[k]
        b = b''.join(self.parts)
        b += b'\0'*(-len(b) % 4)
        self.j['buffers'] = [dict(byteLength=len(b))]
        h = json.dumps(self.j, separators=(',', ':')).encode()
        h += b' '*(-len(h) % 4)
        path.write_bytes(struct.pack('<4sII', b'glTF', 2, 28+len(h)+len(b))+struct.pack('<I4s', len(h), b'JSON')+h+struct.pack('<I4s', len(b), b'BIN\0')+b)
        return 28+len(h)+len(b)
