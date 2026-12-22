/* MeshoptDecoder — a classic-script implementation of the meshoptimizer
   glTF compression codec (EXT_meshopt_compression): the vertex codec
   (versions 0 and 1), the triangle index codec, the index sequence codec,
   and the OCTAHEDRAL / QUATERNION / EXPONENTIAL filters.
   Exposes the same interface THREE.GLTFLoader expects from
   MeshoptDecoder: { supported, ready, decodeGltfBuffer }. */
(function (global) {
  "use strict";

  /* ---------------- vertex codec ---------------- */
  var VERTEX_HEADER = 0xa0;
  var VERTEX_BLOCK_BYTES = 8192;
  var VERTEX_BLOCK_MAX = 256;
  var BYTE_GROUP = 16;
  var BITS_0 = [0, 2, 4, 8];
  var BITS_1 = [0, 1, 2, 4, 8];

  // One byte-plane of a block: a 2-bit-per-group header picks a bit width
  // per group of 16; width 0 is all zeros, width 8 is raw bytes, any other
  // width packs that many bits per byte with an escape byte after the
  // group for each value that is all ones. Returns [newAt, ok].
  function decodeBytes(src, at, end, buffer, widths) {
    var groups = buffer.length / BYTE_GROUP;
    var headerSize = Math.floor((groups + 3) / 4);
    if (end - at < headerSize) return [at, false];
    var headerOff = at;
    var p = at + headerSize;
    for (var g = 0; g < groups; g++) {
      var width = widths[(src[headerOff + (g >> 2)] >> ((g % 4) * 2)) & 3];
      var outOff = g * BYTE_GROUP;
      if (width === 0) {
        buffer.fill(0, outOff, outOff + BYTE_GROUP);
      } else if (width === 8) {
        if (end - p < BYTE_GROUP) return [at, false];
        buffer.set(src.subarray(p, p + BYTE_GROUP), outOff);
        p += BYTE_GROUP;
      } else {
        var packed = (BYTE_GROUP * width) / 8;
        if (end - p < packed) return [at, false];
        var extra = p + packed;
        var sentinel = (1 << width) - 1;
        var i = 0;
        for (var b = 0; b < packed; b++) {
          var byte = src[p + b];
          var per = 8 / width;
          for (var s = 0; s < per; s++) {
            var enc;
            if (width === 1) { enc = byte & 1; byte >>= 1; }
            else { enc = byte >> (8 - width); byte = (byte << width) & 0xff; }
            if (enc === sentinel) {
              if (extra >= end) return [at, false];
              buffer[outOff + i] = src[extra]; extra += 1;
            } else {
              buffer[outOff + i] = enc;
            }
            i += 1;
          }
        }
        p = extra;
      }
    }
    return [p, true];
  }

  function decodeVertices(out, count, size, src) {
    if (size <= 0 || size > 256 || size % 4 !== 0 || out.length < count * size) return false;
    if (src.length < 1 || (src[0] & 0xf0) !== VERTEX_HEADER) return false;
    var version = src[0] & 0x0f;
    if (version > 1) return false;
    var tail = size + (version === 0 ? 0 : Math.floor(size / 4));
    var tailPadded = Math.max(tail, version === 0 ? 32 : 24);
    if (src.length < 1 + tailPadded) return false;
    var last = new Uint8Array(256);
    last.set(src.subarray(src.length - tail, src.length - tail + size));
    var channels = version === 1
      ? src.subarray(src.length - tail + size, src.length - tail + size + size / 4)
      : null;
    var blockMax = Math.min(Math.floor(VERTEX_BLOCK_BYTES / size) & ~15, VERTEX_BLOCK_MAX);
    var at = 1;
    var end = src.length;
    var planes = new Uint8Array(4 * VERTEX_BLOCK_MAX + BYTE_GROUP);
    for (var first = 0; first < count; first += blockMax) {
      var n = Math.min(blockMax, count - first);
      var aligned = (n + BYTE_GROUP - 1) & ~(BYTE_GROUP - 1);
      var control = null;
      if (version === 1) {
        if (end - at < size / 4) return false;
        control = src.subarray(at, at + size / 4);
        at += size / 4;
      }
      for (var k = 0; k < size; k += 4) {
        var j, i;
        for (j = 0; j < 4; j++) {
          var planeOff = j * n;
          var ctrl = version === 1 ? (control[k / 4] >> (j * 2)) & 3 : 0;
          if (version === 1 && ctrl === 3) {
            if (end - at < n) return false;
            planes.set(src.subarray(at, at + n), planeOff);
            at += n;
          } else if (version === 1 && ctrl === 2) {
            planes.fill(0, planeOff, planeOff + n);
          } else {
            var widths = version === 0 ? BITS_0 : BITS_1.slice(ctrl, ctrl + 4);
            var res = decodeBytes(src, at, end, planes.subarray(planeOff, planeOff + aligned), widths);
            if (!res[1]) return false;
            at = res[0];
          }
        }
        var channel = version === 1 ? channels[k / 4] : 0;
        var mode = channel & 3;
        if (mode === 0) {
          for (j = 0; j < 4; j++) {
            var p = last[k + j];
            var base = j * n;
            for (i = 0; i < n; i++) {
              var v = planes[base + i];
              v = ((v >> 1) ^ (v & 1 ? 0xff : 0)) & 0xff;
              v = (v + p) & 0xff;
              out[(first + i) * size + k + j] = v;
              p = v;
            }
            last[k + j] = p;
          }
        } else if (mode === 1) {
          for (j = 0; j < 4; j += 2) {
            var p16 = last[k + j] | (last[k + j + 1] << 8);
            var b0 = j * n, b1 = (j + 1) * n;
            for (i = 0; i < n; i++) {
              var v16 = planes[b0 + i] | (planes[b1 + i] << 8);
              v16 = ((v16 >> 1) ^ (v16 & 1 ? 0xffff : 0)) & 0xffff;
              v16 = (v16 + p16) & 0xffff;
              var o = (first + i) * size + k + j;
              out[o] = v16 & 0xff;
              out[o + 1] = (v16 >> 8) & 0xff;
              p16 = v16;
            }
            last[k + j] = p16 & 0xff;
            last[k + j + 1] = (p16 >> 8) & 0xff;
          }
        } else if (mode === 2) {
          var rot = (32 - (channel >> 4)) & 31;
          var p32 = (last[k] | (last[k + 1] << 8) | (last[k + 2] << 16) | (last[k + 3] << 24)) >>> 0;
          for (i = 0; i < n; i++) {
            var v32 = (planes[i] | (planes[n + i] << 8) | (planes[2 * n + i] << 16) | (planes[3 * n + i] << 24)) >>> 0;
            v32 = (((v32 << rot) | (v32 >>> ((32 - rot) & 31))) ^ p32) >>> 0;
            var oo = (first + i) * size + k;
            out[oo] = v32 & 0xff;
            out[oo + 1] = (v32 >> 8) & 0xff;
            out[oo + 2] = (v32 >> 16) & 0xff;
            out[oo + 3] = (v32 >> 24) & 0xff;
            p32 = v32;
          }
          last[k] = p32 & 0xff;
          last[k + 1] = (p32 >> 8) & 0xff;
          last[k + 2] = (p32 >> 16) & 0xff;
          last[k + 3] = (p32 >> 24) & 0xff;
        } else {
          return false;
        }
      }
    }
    return end - at === tailPadded;
  }

  /* ---------------- index codecs ---------------- */
  function decodeVbyte(src, at) {
    var v = 0, shift = 0, p = at;
    for (var i = 0; i < 5; i++) {
      if (p >= src.length) return [0, at, false];
      var b = src[p]; p += 1;
      v |= (b & 127) << shift;
      shift += 7;
      if (b < 128) return [v >>> 0, p, true];
    }
    return [v >>> 0, p, true];
  }

  function decodeIndex(src, at, last) {
    var r = decodeVbyte(src, at);
    if (!r[2]) return [0, at, false];
    var v = r[0];
    var d = ((v >>> 1) ^ (v & 1 ? 0xffffffff : 0)) >>> 0;
    return [(last + d) >>> 0, r[1], true];
  }

  var INDEX_HEADER = 0xe0;
  function decodeTriangles(out, count, size, src) {
    if (count % 3 !== 0 || (size !== 2 && size !== 4) || out.length < count * size) return false;
    if (src.length < 1 + count / 3 + 16 || (src[0] & 0xf0) !== INDEX_HEADER) return false;
    var version = src[0] & 0x0f;
    if (version > 1) return false;
    var view = size === 2
      ? new Uint16Array(out.buffer, out.byteOffset, count)
      : new Uint32Array(out.buffer, out.byteOffset, count);
    var edges = new Uint32Array(32).fill(0xffffffff);
    var vertices = new Uint32Array(16).fill(0xffffffff);
    var edgeAt = 0, vertexAt = 0;
    var next = 0, last = 0;
    var fecMax = version >= 1 ? 13 : 15;
    var code = 1;
    var data = 1 + count / 3;
    var safeEnd = src.length - 16;
    var aux = src.subarray(safeEnd, safeEnd + 16);

    function pushVertex(v, advance) {
      vertices[vertexAt] = v;
      if (advance) vertexAt = (vertexAt + 1) & 15;
    }
    function pushEdge(a, b) {
      edges[edgeAt * 2] = a;
      edges[edgeAt * 2 + 1] = b;
      edgeAt = (edgeAt + 1) & 15;
    }

    for (var i = 0; i < count; i += 3) {
      if (data > safeEnd) return false;
      var tri = src[code]; code += 1;
      var a, b, c, r;
      if (tri < 0xf0) {
        var fe = tri >> 4;
        var ei = ((edgeAt - 1 - fe) & 15) * 2;
        a = edges[ei]; b = edges[ei + 1];
        var fec = tri & 15;
        if (fec < fecMax) {
          if (fec === 0) { c = next; next += 1; }
          else c = vertices[(vertexAt - 1 - fec) & 15];
          view[i] = a; view[i + 1] = b; view[i + 2] = c;
          pushVertex(c, fec === 0);
        } else {
          if (fec !== 15) {
            c = (last + (fec - (fec ^ 3))) >>> 0;
          } else {
            r = decodeIndex(src, data, last);
            if (!r[2]) return false;
            c = r[0]; data = r[1];
          }
          last = c;
          view[i] = a; view[i + 1] = b; view[i + 2] = c;
          pushVertex(c, true);
        }
        pushEdge(c, b);
        pushEdge(a, c);
      } else if (tri < 0xfe) {
        var x = aux[tri & 15];
        var feb2 = x >> 4, fec2 = x & 15;
        a = next; next += 1;
        if (feb2 === 0) { b = next; next += 1; }
        else b = vertices[(vertexAt - feb2) & 15];
        if (fec2 === 0) { c = next; next += 1; }
        else c = vertices[(vertexAt - fec2) & 15];
        view[i] = a; view[i + 1] = b; view[i + 2] = c;
        pushVertex(a, true);
        pushVertex(b, feb2 === 0);
        pushVertex(c, fec2 === 0);
        pushEdge(b, a);
        pushEdge(c, b);
        pushEdge(a, c);
      } else {
        if (data >= src.length) return false;
        var xx = src[data]; data += 1;
        var fea = tri === 0xfe ? 0 : 15;
        var feb = xx >> 4, fec3 = xx & 15;
        if (xx === 0) next = 0;
        a = 0; b = 0; c = 0;
        if (fea === 0) { a = next; next += 1; }
        if (feb === 0) { b = next; next += 1; }
        else b = vertices[(vertexAt - feb) & 15];
        if (fec3 === 0) { c = next; next += 1; }
        else c = vertices[(vertexAt - fec3) & 15];
        var ok = true;
        if (fea === 15) { r = decodeIndex(src, data, last); if (!r[2]) return false; a = r[0]; data = r[1]; last = a; }
        if (feb === 15) { r = decodeIndex(src, data, last); if (!r[2]) return false; b = r[0]; data = r[1]; last = b; }
        if (fec3 === 15) { r = decodeIndex(src, data, last); if (!r[2]) return false; c = r[0]; data = r[1]; last = c; }
        if (!ok) return false;
        view[i] = a; view[i + 1] = b; view[i + 2] = c;
        pushVertex(a, true);
        pushVertex(b, feb === 0 || feb === 15);
        pushVertex(c, fec3 === 0 || fec3 === 15);
        pushEdge(b, a);
        pushEdge(c, b);
        pushEdge(a, c);
      }
    }
    return data === safeEnd;
  }

  var SEQUENCE_HEADER = 0xd0;
  function decodeSequence(out, count, size, src) {
    if ((size !== 2 && size !== 4) || out.length < count * size) return false;
    if (src.length < 1 + count + 4 || (src[0] & 0xf0) !== SEQUENCE_HEADER || (src[0] & 0x0f) > 1) return false;
    var view = size === 2
      ? new Uint16Array(out.buffer, out.byteOffset, count)
      : new Uint32Array(out.buffer, out.byteOffset, count);
    var data = 1;
    var safeEnd = src.length - 4;
    var last = [0, 0];
    for (var i = 0; i < count; i++) {
      if (data >= safeEnd) return false;
      var r = decodeVbyte(src, data);
      if (!r[2]) return false;
      var v = r[0]; data = r[1];
      var which = v & 1;
      v >>>= 1;
      var d = ((v >>> 1) ^ (v & 1 ? 0xffffffff : 0)) >>> 0;
      var index = (last[which] + d) >>> 0;
      last[which] = index;
      view[i] = index;
    }
    return data === safeEnd;
  }

  /* ---------------- filters ---------------- */
  function roundHalfAway(v) { return Math.trunc(v + (v >= 0 ? 0.5 : -0.5)); }

  function filterOctahedral(out, count, stride) {
    if (stride !== 4 && stride !== 8) return false;
    var dv = new DataView(out.buffer, out.byteOffset, out.length);
    for (var i = 0; i < count; i++) {
      var x, y, one;
      if (stride === 4) {
        x = dv.getInt8(i * 4); y = dv.getInt8(i * 4 + 1); one = dv.getInt8(i * 4 + 2);
      } else {
        x = dv.getInt16(i * 8, true); y = dv.getInt16(i * 8 + 2, true); one = dv.getInt16(i * 8 + 4, true);
      }
      var z = one - Math.abs(x) - Math.abs(y);
      var t = Math.min(z, 0);
      x += x >= 0 ? t : -t;
      y += y >= 0 ? t : -t;
      var l = Math.sqrt(x * x + y * y + z * z);
      var s = (stride === 4 ? 127 : 32767) / (l > 0 ? l : 1);
      if (stride === 4) {
        dv.setInt8(i * 4, roundHalfAway(x * s));
        dv.setInt8(i * 4 + 1, roundHalfAway(y * s));
        dv.setInt8(i * 4 + 2, roundHalfAway(z * s));
      } else {
        dv.setInt16(i * 8, roundHalfAway(x * s), true);
        dv.setInt16(i * 8 + 2, roundHalfAway(y * s), true);
        dv.setInt16(i * 8 + 4, roundHalfAway(z * s), true);
      }
    }
    return true;
  }

  function filterQuaternion(out, count, stride) {
    if (stride !== 8) return false;
    var dv = new DataView(out.buffer, out.byteOffset, out.length);
    var scale = 1 / Math.sqrt(2);
    for (var i = 0; i < count; i++) {
      var p = [dv.getInt16(i * 8, true), dv.getInt16(i * 8 + 2, true), dv.getInt16(i * 8 + 4, true), dv.getInt16(i * 8 + 6, true)];
      var sf = p[3] | 3;
      var ss = scale / sf;
      var x = p[0] * ss, y = p[1] * ss, z = p[2] * ss;
      var ww = 1 - x * x - y * y - z * z;
      var w = Math.sqrt(Math.max(ww, 0));
      var qc = p[3] & 3;
      var vals = [0, 0, 0, 0];
      vals[(qc + 1) & 3] = roundHalfAway(x * 32767);
      vals[(qc + 2) & 3] = roundHalfAway(y * 32767);
      vals[(qc + 3) & 3] = roundHalfAway(z * 32767);
      vals[qc & 3] = Math.trunc(w * 32767 + 0.5);
      for (var j = 0; j < 4; j++) dv.setInt16(i * 8 + j * 2, vals[j], true);
    }
    return true;
  }

  function filterExponential(out, count, stride) {
    if (stride % 4 !== 0) return false;
    var dv = new DataView(out.buffer, out.byteOffset, out.length);
    var n = (count * stride) / 4;
    for (var i = 0; i < n; i++) {
      var v = dv.getUint32(i * 4, true);
      var e = (v | 0) >> 24;
      var m = ((v << 8) | 0) >> 8;
      dv.setFloat32(i * 4, m * Math.pow(2, e), true);
    }
    return true;
  }

  /* ---------------- GLTFLoader-facing API ---------------- */
  function decodeGltfBuffer(target, count, byteStride, source, mode, filter) {
    var ok;
    if (mode === "ATTRIBUTES") ok = decodeVertices(target, count, byteStride, source);
    else if (mode === "TRIANGLES") ok = decodeTriangles(target, count, byteStride, source);
    else if (mode === "INDICES") ok = decodeSequence(target, count, byteStride, source);
    else throw new Error("MeshoptDecoder: unknown mode " + mode);
    if (!ok) throw new Error("MeshoptDecoder: failed to decode " + mode + " buffer");
    if (mode === "ATTRIBUTES" && filter && filter !== "NONE") {
      if (filter === "OCTAHEDRAL") ok = filterOctahedral(target, count, byteStride);
      else if (filter === "QUATERNION") ok = filterQuaternion(target, count, byteStride);
      else if (filter === "EXPONENTIAL") ok = filterExponential(target, count, byteStride);
      else throw new Error("MeshoptDecoder: unknown filter " + filter);
      if (!ok) throw new Error("MeshoptDecoder: filter " + filter + " failed");
    }
  }

  global.MeshoptDecoder = {
    supported: true,
    ready: Promise.resolve(),
    decodeGltfBuffer: decodeGltfBuffer
  };
})(typeof window !== "undefined" ? window : globalThis);
