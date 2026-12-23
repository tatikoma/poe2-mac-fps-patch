"""Prove that the game's GPU-particle update shaders do not depend on dispatch order.

Usage: shaders.py --shipped [--jobs N]   the shaders that ship with the game
       shaders.py                        the shaders the game compiled on this Mac
       shaders.py --prove FILE.ll ...    the verdict for disassembled kernels

Reads the game's Metal shaders, disassembles the compute kernels with llvm-dis
and checks every memory access. Only shaders that pass are listed in
independent.allow, the allow-list used by the Metal module. The list and the
record behind it, shaders.json, are written next to this file. Nothing in the
game folder is changed. Never starts the game.

The shaders come from two places. What the game compiled on this Mac lies in
Cache/ShaderCacheMetal and is read by a run without arguments. Most particle
shaders, however, ship precompiled in Bundles2/ShadersMetal: those are read by
--shipped, which takes minutes and is needed once per game update.

What is proven for an accepted shader (family gpu-particle-update-v2):
  * every ordinary store goes to the record of the thread's own particle
    (table 1 entry 0, 28 words per particle) or to its own slot in the index
    buffer (table 1 entry 2);
  * every ordinary load from the particle buffer reads the thread's own record;
  * the only other writes are commutative atomics (add / exchange) on the
    shared grid entries, which the shader never reads with an ordinary load;
  * values returned by those atomics reach nothing but the grid itself;
  * there are no texture writes and no other calls that take device pointers.
The particle index is base(emitter) + thread mod count, where the emitter id
comes from the constant block of this very dispatch. Two dispatches whose
emitters own different particles therefore touch disjoint particle records.
That last condition is data, not code: the Metal module checks it for every
pass, from the emitter numbers and, when it can read them, the emitter records.
"""
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import re
import struct
import subprocess as sp
import sys
import tempfile
import threading
import time

import bundles

FAMILY = 'gpu-particle-update-v2'
LLVM_DIS = Path('/opt/homebrew/opt/llvm/bin/llvm-dis')
RECORD = 28          # 32-bit words in one particle record
EMITTER = 40         # 32-bit words in one emitter descriptor
BASE_FIELD = 35      # word holding the emitter's first particle index
MASK30 = 0x3FFFFFFF
SSA = r'%[-.A-Za-z_0-9]+'
OPERAND = r'(?:%[-.A-Za-z_0-9]+|@[-.\w$?"\\]+|-?\d+|true|false|undef|poison|zeroinitializer|null)'
INT_OPS = {'add', 'sub', 'mul', 'shl', 'lshr', 'ashr', 'and', 'or', 'xor', 'udiv', 'urem', 'sdiv', 'srem'}
SIZES = {'i8': 1, 'i16': 2, 'half': 2, 'i32': 4, 'float': 4, 'i64': 8, 'double': 8}
# Commutative read-modify-write operations. Exchange is accepted only when
# its result is unused (it then acts as a store into a slot chosen by atomics).
ATOMIC_RMW = {'add', 'sub', 'min', 'max', 'and', 'or', 'xor'}
READ_ONLY_CALLS = ('air.sample_texture', 'air.read_texture', 'air.gather_texture', 'air.get_')
SYNC_CALLS = ('air.atomic.fence', 'air.simdgroup.barrier', 'air.wg.barrier', 'air.mem.barrier')


class Reject(Exception):
    """The shader is not proven independent. The message says why."""


class Shader:
    def __init__(self, text):
        self.nodes = []
        self.ids = {}
        self.defs = {}
        self.where = {}
        self.blocks = {}
        self.order = []
        self.vcache = {}
        self.pcache = {}
        self.parse(text)

    # ---- hash-consed expressions ------------------------------------------
    def mk(self, *node):
        i = self.ids.get(node)
        if i is None:
            i = self.ids[node] = len(self.nodes)
            self.nodes.append(node)
        return i

    def aff(self, const, terms):
        return self.mk('aff', const, tuple(sorted((a, k) for a, k in terms.items() if k)))

    def const(self, value):
        return self.aff(value, {})

    def atom(self, *node):
        return self.aff(0, {self.mk(*node): 1})

    def parts(self, i):
        node = self.nodes[i]
        return node[1], dict(node[2])

    def add(self, a, b, sign=1):
        ca, ta = self.parts(a)
        cb, tb = self.parts(b)
        for k, v in tb.items():
            ta[k] = ta.get(k, 0) + sign * v
        return self.aff(ca + sign * cb, ta)

    def scale(self, a, k):
        c, t = self.parts(a)
        return self.aff(c * k, {x: v * k for x, v in t.items()})

    def constant(self, i):
        c, t = self.parts(i)
        return None if t else c

    def single(self, i):
        """The node of the only term when the value is exactly one atom."""
        c, t = self.parts(i)
        if c == 0 and len(t) == 1 and next(iter(t.values())) == 1:
            return self.nodes[next(iter(t))]
        return None

    # ---- parsing ----------------------------------------------------------
    def parse(self, text):
        m = re.search(r'^define void @([-.\w]+)\((.*)\)[^()\n]*\{$', text, re.M)
        if not m:
            raise Reject('no kernel definition')
        self.name = m[1]
        args = [a.strip() for a in m[2].split(',')]
        if (len(args) != 5 or not args[0].startswith('<3 x i32> %0')
                or any(not args[i].startswith(f'ptr addrspace(2) %{i}') for i in (2, 3, 4))):
            raise Reject('unexpected kernel signature')
        meta = dict(re.findall(r'^(!\d+) = !\{(.*)\}$', text, re.M))
        kernel = re.search(r'^!air\.kernel = !\{(!\d+)\}', text, re.M)
        first = [v for v in meta.values() if v.startswith('i32 0, !"air.thread_position_in_grid"')]
        table = [v for v in meta.values() if v.startswith('i32 2, !"air.indirect_buffer"')
                 and '!"air.location_index", i32 2, i32 1' in v]
        if not kernel or len(first) != 1 or len(table) != 1:
            raise Reject('unexpected kernel arguments')
        body = text[m.end():]
        end = body.find('\n}\n')
        if end < 0:
            raise Reject('unterminated function')
        body = body[:end]
        if '\ndefine ' in text[m.end() + end:]:
            raise Reject('more than one function')
        block = '5'
        self.blocks[block] = []
        self.order.append(block)
        pending = None
        for raw in body.splitlines()[1:]:
            line = raw.split(' ;', 1)[0].rstrip() if raw and raw[0] != ' ' else raw.rstrip()
            if not line:
                continue
            if pending is not None:
                # A switch lists its cases on the following lines.
                if line == '  ]':
                    self.blocks[block].append(pending + ' ]')
                    pending = None
                elif re.fullmatch(r'    i\d+ (?:-?\d+|true|false), label %[-.\w]+', line):
                    pending += ' ' + line.strip()
                else:
                    raise Reject('unreadable switch')
                continue
            if line.startswith('  switch ') and line.endswith('['):
                pending = line.strip()
                continue
            label = re.match(r'^([-.\w]+):', line)
            if label:
                block = label[1]
                if block in self.blocks:
                    raise Reject('duplicate block')
                self.blocks[block] = []
                self.order.append(block)
                continue
            if not line.startswith('  '):
                raise Reject('unexpected line ' + line[:40])
            # Metadata attachments (!tbaa, !alias.scope, ...) do not change behaviour.
            inst = re.sub(r'(?:, ![-.\w]+ !\d+)+$', '', line.strip())
            d = re.match('(' + SSA + r') = (.+)$', inst)
            if d:
                if d[1] in self.defs:
                    raise Reject('redefinition')
                self.defs[d[1]] = d[2]
                self.where[d[1]] = block
            self.blocks[block].append(inst)
        if pending is not None:
            raise Reject('unterminated switch')
        for name, insts in self.blocks.items():
            if not insts or not insts[-1].startswith(('br ', 'ret ', 'switch ', 'unreachable')):
                raise Reject('block without terminator')

    # ---- integer values ---------------------------------------------------
    def val(self, tok):
        tok = tok.strip()
        if tok[0] != '%':
            if re.fullmatch(r'-?\d+', tok):
                return self.const(int(tok))
            return self.atom('lit', tok)
        got = self.vcache.get(tok)
        if got is None:
            self.vcache[tok] = self.atom('cycle', tok)
            got = self.vcache[tok] = self.value(tok)
        return got

    def value(self, tok):
        d = self.defs.get(tok)
        if d is None:
            return self.atom('opaque', tok)
        op = d.split(' ', 1)[0]
        if op in INT_OPS:
            m = re.fullmatch(op + r'(?: nuw| nsw| exact| disjoint)* i(?:32|64) (' + OPERAND + '), (' + OPERAND + ')', d)
            if not m:
                return self.atom('opaque', tok)
            a, b = self.val(m[1]), self.val(m[2])
            ka, kb = self.constant(a), self.constant(b)
            if op == 'add':
                return self.add(a, b)
            if op == 'sub':
                return self.add(a, b, -1)
            if op == 'mul' and (ka is not None or kb is not None):
                return self.scale(b, ka) if ka is not None else self.scale(a, kb)
            if op == 'mul':
                return self.atom('mul', *sorted((a, b)))
            if op == 'shl' and kb is not None and 0 <= kb < 32:
                return self.scale(a, 1 << kb)
            if op == 'or' and kb is not None and 0 <= kb < self.alignment(a):
                return self.add(a, b)
            if op in ('and', 'or', 'xor') and ka is not None:
                a, b = b, a
            return self.atom(op, a, b)
        if op in ('zext', 'sext', 'trunc'):
            m = re.fullmatch(op + r'(?: nneg| nuw| nsw)* i(\d+) (' + OPERAND + r') to i(\d+)', d)
            if not m:
                return self.atom('opaque', tok)
            if {m[1], m[3]} <= {'32', '64'}:
                return self.val(m[2])
            return self.atom(op, m[1], m[3], self.val(m[2]))
        if op == 'extractelement':
            m = re.fullmatch(r'extractelement <3 x i32> %0, i(?:32|64) ([012])', d)
            return self.atom('gid', int(m[1])) if m else self.atom('opaque', tok)
        if op == 'load':
            m = re.fullmatch(r'load (i32|float), ptr addrspace\(([12])\) (' + SSA + r')(?:, align \d+)?', d)
            if not m:
                return self.atom('opaque', tok)
            root, off = self.ptr(m[3])
            return self.atom('load', int(m[2]), root, off)
        if op == 'select':
            m = re.fullmatch(r'select i1 (' + OPERAND + r'), i(?:32|64) (' + OPERAND + r'), i(?:32|64) (' + OPERAND + ')', d)
            if not m:
                return self.atom('opaque', tok)
            return self.atom('select', self.val(m[1]), self.val(m[2]), self.val(m[3]))
        if op == 'icmp':
            m = re.fullmatch(r'icmp (\w+) i(?:32|64) (' + OPERAND + '), (' + OPERAND + ')', d)
            if not m:
                return self.atom('opaque', tok)
            return self.atom('icmp', m[1], self.val(m[2]), self.val(m[3]))
        return self.atom('opaque', tok)

    def alignment(self, a):
        """Largest power of two that divides every coefficient and the constant."""
        c, t = self.parts(a)
        bits = c
        for k in t.values():
            bits |= k
        return (bits & -bits) if bits else 1 << 32

    # ---- pointers ---------------------------------------------------------
    def ptr(self, tok):
        got = self.pcache.get(tok)
        if got is None:
            self.pcache[tok] = (self.mk('opaque', tok), self.const(0))
            got = self.pcache[tok] = self.pointer(tok)
        return got

    def pointer(self, tok):
        zero = self.const(0)
        if tok in ('%2', '%3', '%4'):
            return self.mk('arg', int(tok[1:])), zero
        if tok[0] == '@':
            return self.mk('global', tok), zero
        d = self.defs.get(tok, '')
        unknown = (self.mk('opaque', tok), zero)
        if d.startswith('bitcast '):
            m = re.fullmatch(r'bitcast ptr(?: addrspace\(\d+\))? (' + OPERAND + r') to ptr(?: addrspace\(\d+\))?', d)
            return self.ptr(m[1]) if m else unknown
        if d.startswith('alloca '):
            return self.mk('alloca', tok), zero
        if d.startswith('load ptr'):
            m = re.fullmatch(r'load ptr(?: addrspace\(\d+\))?, ptr(?: addrspace\(\d+\))? (' + SSA + r')(?:, align \d+)?', d)
            if not m:
                return unknown
            return self.mk('deref', *self.ptr(m[1])), zero
        if d.startswith('getelementptr '):
            m = re.fullmatch(r'getelementptr (?:inbounds |nuw |nusw )*(.+?), ptr(?: addrspace\(\d+\))? (' + OPERAND
                             + r')((?:, i(?:32|64) ' + OPERAND + ')+)', d)
            if not m:
                return unknown
            ty = m[1]
            idx = [x.split(' ', 1)[1] for x in m[3].split(', ')[1:]]
            root, off = self.ptr(m[2])
            if ty.startswith('%struct__desc'):
                if len(idx) > 2:
                    return unknown
                off = self.add(off, self.scale(self.val(idx[0]), 24))
                if len(idx) == 2:
                    field = self.constant(self.val(idx[1]))
                    if field not in (0, 1, 2):
                        return unknown
                    off = self.add(off, self.const(8 * field))
                return root, off
            if ty in SIZES and len(idx) == 1:
                return root, self.add(off, self.scale(self.val(idx[0]), SIZES[ty]))
            arr = re.fullmatch(r'\[(\d+) x (\w+)\]', ty)
            if arr and arr[2] in SIZES and len(idx) == 2:
                size = SIZES[arr[2]]
                off = self.add(off, self.scale(self.val(idx[0]), size * int(arr[1])))
                return root, self.add(off, self.scale(self.val(idx[1]), size))
            return unknown
        return unknown

    # ---- well-known shapes ------------------------------------------------
    def table(self, n):
        """Descriptor table n of the top-level argument buffer."""
        return self.mk('deref', self.mk('arg', 2), self.const(8 * n))

    def entry(self, root):
        """(table, index) when root is the buffer pointer of a table entry."""
        node = self.nodes[root]
        if node[0] != 'deref':
            return None
        base = self.nodes[node[1]]
        off = self.constant(node[2])
        if base[0] != 'deref' or self.nodes[base[1]] != ('arg', 2) or off is None or off % 24:
            return None
        which = self.constant(base[2])
        if which not in (0, 8, 16):
            return None
        return which // 8, off // 24

    def block_of(self, root):
        """Offset in the top-level buffer when root is a per-dispatch constant block."""
        node = self.nodes[root]
        if node[0] == 'deref' and self.nodes[node[1]] == ('arg', 2):
            off = self.constant(node[2])
            if off is not None and off >= 24 and off % 8 == 0:
                return off
        return None

    def gidsum(self, a):
        c, t = self.parts(a)
        return c == 0 and t == {self.mk('gid', k): 1 for k in range(3)}

    def particle(self, a):
        """Recognise base(emitter of this dispatch) + thread mod count.

        Returns (constant block offset, bytes per slot, emitter id offset) or None.
        """
        c, t = self.parts(a)
        if c or len(t) != 2 or set(t.values()) != {1}:
            return None
        base = local = None
        for atom in t:
            node = self.nodes[atom]
            if node[0] == 'load':
                base = node
            elif node[0] == 'urem':
                local = node
        if not base or not local:
            return None
        # local = (x + y + z) mod count, count = first word of the constant block
        count = self.single(local[2])
        if not self.gidsum(local[1]) or not count or count[0] != 'load' or count[1] != 2:
            return None
        where = self.block_of(count[2])
        if where is None or self.constant(count[3]) != 0:
            return None
        # base = emitters[id * 40 + 35], id = block[slot * stride + offset]
        if base[1] != 1 or self.entry(base[2]) != (1, 4):
            return None
        c, t = self.parts(base[3])
        if c != 4 * BASE_FIELD or len(t) != 1:
            return None
        (ident, k), = t.items()
        ident = self.nodes[ident]
        if k != 4 * EMITTER or ident[0] != 'load' or ident[1] != 2 or self.block_of(ident[2]) != where:
            return None
        c, t = self.parts(ident[3])
        if len(t) != 1 or c <= 0 or c % 4:
            return None
        (slot, stride), = t.items()
        slot = self.nodes[slot]
        if stride <= 0 or stride % 4 or slot[0] != 'udiv' or slot[2] != local[2]:
            return None
        guard = self.single(slot[1])
        if (not guard or guard[0] != 'select' or not self.gidsum(guard[2])
                or self.constant(guard[3]) != 0):
            return None
        # The guard is thread < count * slots, slots = another word of the same block.
        cond = self.single(guard[1])
        if not cond or cond[0] != 'icmp' or cond[1] != 'ult' or not self.gidsum(cond[2]):
            return None
        total = self.single(cond[3])
        if not total or total[0] != 'mul' or local[2] not in total[1:]:
            return None
        other = total[2] if total[1] == local[2] else total[1]
        slots = self.single(other)
        if not slots or slots[0] != 'load' or slots[1] != 2 or self.block_of(slots[2]) != where:
            return None
        many = self.constant(slots[3])
        if many is None or many <= 0 or many % 4:
            return None
        return where, stride, c, many

    def record(self, off):
        """Word inside the thread's own particle record, or None."""
        c, t = self.parts(off)
        if c % 4 or not 0 <= c < 4 * RECORD or not t or set(t.values()) != {4 * RECORD}:
            return None
        layout = self.particle(self.aff(0, {a: 1 for a in t}))
        return layout and (layout, c // 4)

    def own_slot(self, off):
        """index[particle & mask]: the thread's own word in the index buffer."""
        c, t = self.parts(off)
        if c or len(t) != 1:
            return None
        (atom, k), = t.items()
        node = self.nodes[atom]
        if k != 4 or node[0] != 'and' or self.constant(node[2]) != MASK30:
            return None
        return self.particle(node[1])

    # ---- the proof --------------------------------------------------------
    def prove(self):
        if not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]{0,30}', self.name):
            raise Reject('unexpected kernel name')
        layouts = set()
        plain = {}           # table 1 entry -> kinds of ordinary access
        roots = set()        # every (table, entry) read with an ordinary load
        grid = set()
        results = []         # atomic results
        exchanged = set()
        for block in self.order:
            for inst in self.blocks[block]:
                d = re.match('(' + SSA + r') = (.+)$', inst)
                name, body = (d[1], d[2]) if d else (None, inst)
                op = body.split(' ', 1)[0]
                if op in ('inttoptr', 'ptrtoint', 'addrspacecast', 'invoke', 'callbr', 'va_arg',
                          'atomicrmw', 'cmpxchg', 'indirectbr', 'resume'):
                    raise Reject('unsupported instruction ' + op)
                if op == 'store':
                    m = re.fullmatch(r'store (\S+|<[^>]+>|\[[^\]]+\]) (.+), ptr(?: addrspace\((\d+)\))? (' + SSA
                                     + r')(?:, align \d+)?', body)
                    if not m:
                        raise Reject('unreadable store')
                    space = int(m[3] or 0)
                    if space in (0, 3):
                        root = self.nodes[self.ptr(m[4])[0]]
                        if space == 0 and root[0] != 'alloca':
                            raise Reject('store through an unknown local pointer')
                        continue
                    if space != 1 or m[1] not in ('i32', 'float'):
                        raise Reject('store to address space %d of type %s' % (space, m[1]))
                    root, off = self.ptr(m[4])
                    where = self.entry(root)
                    if where == (1, 0):
                        hit = self.record(off)
                        if not hit:
                            raise Reject('store outside the own particle record')
                        layouts.add(hit[0])
                    elif where == (1, 2):
                        hit = self.own_slot(off)
                        if not hit:
                            raise Reject('store outside the own index slot')
                        layouts.add(hit)
                    else:
                        raise Reject('store to an unexpected resource')
                    plain.setdefault(where[1], set()).add('store')
                    continue
                if op == 'load':
                    m = re.fullmatch(r'load (.+?), ptr(?: addrspace\((\d+)\))? (' + SSA + r')(?:, align \d+)?', body)
                    if not m:
                        raise Reject('unreadable load')
                    if int(m[2] or 0) != 1:
                        continue
                    if m[1] not in ('i32', 'float'):
                        raise Reject('wide load from device memory')
                    root, off = self.ptr(m[3])
                    where = self.entry(root)
                    if where is None:
                        raise Reject('load from an unknown resource')
                    roots.add(where)
                    if where[0] == 1:
                        if where[1] == 0:
                            hit = self.record(off)
                            if not hit:
                                raise Reject('load of a foreign particle record')
                            layouts.add(hit[0])
                        elif where[1] == 2:
                            raise Reject('load from the index buffer')
                        plain.setdefault(where[1], set()).add('load')
                    continue
                if op in ('call', 'tail', 'musttail', 'notail'):
                    m = re.search(r'call (?:[\w ]+? )??(void|[^@(]+?) @([-.\w]+)\((.*)\)(?: #\d+)?$', body)
                    if not m:
                        raise Reject('unreadable call')
                    callee, args = m[2], m[3]
                    if callee.startswith('air.atomic.global.'):
                        kind = callee.split('.')[3]
                        a = re.match(r'ptr addrspace\(1\) (' + SSA + ')', args)
                        if not a or args.count('ptr') != 1:
                            raise Reject('unreadable atomic')
                        root, _ = self.ptr(a[1])
                        where = self.entry(root)
                        if not where or where[0] != 1 or where[1] in (0, 2, 4):
                            raise Reject('atomic on an unexpected resource')
                        if kind == 'xchg':
                            exchanged.add(name)
                        elif kind not in ATOMIC_RMW:
                            raise Reject('order-dependent atomic ' + kind)
                        grid.add(where[1])
                        results.append(name)
                    elif callee.startswith(READ_ONLY_CALLS) or callee.startswith(SYNC_CALLS):
                        pass
                    elif 'ptr' in args or 'ptr' in m[1]:
                        raise Reject('call with pointers ' + callee)
                    elif not callee.startswith(('air.', 'llvm.')):
                        raise Reject('call to ' + callee)
                    continue
        if 0 not in plain or 'store' not in plain[0]:
            raise Reject('no particle stores')
        if len(layouts) != 1:
            raise Reject('several particle index forms')
        if not grid or grid & set(plain):
            raise Reject('grid entries are also read or written directly')
        self.feedback(results, exchanged)
        where, stride, ident, many = next(iter(layouts))
        loads = sorted(roots - {(1, 0)})
        if (len(grid) > 4 or len(loads) > 16 or max([*grid, *(e for _, e in loads)]) > 63
                or where > 248 or stride > 65535 or ident > 65535 or many > 4092):
            raise Reject('layout outside the supported limits')
        return dict(family=FAMILY, name=self.name, block=where, slot_bytes=stride, id_offset=ident,
                    count_offset=many, index=2 in plain, grid=sorted(grid),
                    reads=sorted(set(plain) - {0, 2}), loads=[list(x) for x in loads])

    def feedback(self, results, exchanged):
        """Values returned by atomics must not reach anything but the grid."""
        users = {}
        for block in self.order:
            for inst in self.blocks[block]:
                d = re.match('(' + SSA + r') = (.+)$', inst)
                body = d[2] if d else inst
                for used in set(re.findall(SSA, body)):
                    users.setdefault(used, []).append((block, inst))
        tainted = set(results)
        work = list(results)
        while work:
            name = work.pop()
            for block, inst in users.get(name, ()):
                if name in exchanged:
                    raise Reject('the result of an atomic exchange is used')
                d = re.match('(' + SSA + r') = (.+)$', inst)
                body = d[2] if d else inst
                op = body.split(' ', 1)[0]
                if d and op in INT_OPS | {'zext', 'sext', 'trunc', 'icmp', 'fcmp', 'select', 'uitofp', 'sitofp',
                                          'fmul', 'fadd', 'fsub', 'fdiv', 'fneg', 'fptoui', 'fptosi', 'getelementptr',
                                          'bitcast'}:
                    pass
                elif d and op in ('call', 'tail') and re.search(r'@air\.(min|max)\.[us]\.i32\(', body) and 'ptr' not in body:
                    pass
                elif op in ('call', 'tail') and '@air.atomic.global.' in body:
                    if d and d[1] not in tainted and d[1] not in exchanged:
                        raise Reject('atomic results feed another counter')
                    continue
                elif op == 'br':
                    self.triangle(block, body)
                    continue
                else:
                    raise Reject('atomic result reaches ' + op)
                if d[1] not in tainted:
                    tainted.add(d[1])
                    work.append(d[1])

    def triangle(self, block, branch):
        """A branch on a grid value may only skip a block of grid updates."""
        m = re.fullmatch(r'br i1 (' + SSA + r'), label %([-.\w]+), label %([-.\w]+)', branch)
        if not m:
            raise Reject('unexpected branch on an atomic result')
        for side, join in ((m[2], m[3]), (m[3], m[2])):
            insts = self.blocks.get(side, [])
            if not insts or insts[-1] != 'br label %' + join:
                continue
            for inst in insts[:-1]:
                d = re.match('(' + SSA + r') = (.+)$', inst)
                body = d[2] if d else inst
                op = body.split(' ', 1)[0]
                if op in ('store', 'load', 'phi') or (op in ('call', 'tail') and '@air.atomic.global.' not in body):
                    raise Reject('guarded block does more than update the grid')
            for inst in self.blocks[join]:
                phi = re.match(SSA + r' = phi \S+(?: \S+)*? ((?:\[ [^\]]+ \](?:, )?)+)$', inst)
                if not inst.split(' = ', 1)[-1].startswith('phi '):
                    break
                if not phi:
                    raise Reject('unreadable phi')
                incoming = dict((b, v) for v, b in re.findall(r'\[ ([^,\]]+), %([-.\w]+) \]', phi[1]))
                if incoming.get(side) != incoming.get(block) or side not in incoming:
                    raise Reject('a value depends on the grid state')
            return
        raise Reject('unexpected control flow after an atomic')


def prove(text):
    """Return the layout facts of a proven shader or raise Reject."""
    return Shader(text).prove()


# ---- cache scan ------------------------------------------------------------
WRAPPER = b'\xde\xc0\x17\x0b'
KERNEL = b'TYPE\x01\x00\x02'


def bitcode(data):
    """The LLVM bitcode of a library that holds exactly one function, or None.

    The Metal module applies the same rule to the bytes the game hands to Metal,
    so both sides hash the same range.
    """
    start = data.find(b'MTLB')
    if start < 0:
        return None
    at = data.find(WRAPPER, start)
    if at < 0 or at + 20 > len(data) or data.find(WRAPPER, at + 4) >= 0:
        return None
    off, size = struct.unpack_from('<II', data, at + 8)
    if off < 20 or size < 8 or at + off + size > len(data):
        return None
    return data[at + off:at + off + size]


def disassemble(code):
    """The textual IR of one bitcode blob, or None."""
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / 'kernel.bc'
        src.write_bytes(code)
        try:
            run = sp.run([LLVM_DIS, '-o', '-', src], capture_output=True, timeout=120)
        except (OSError, sp.TimeoutExpired):
            return None
    return run.stdout.decode('utf-8', 'replace') if run.returncode == 0 else None


def judge(code):
    """The verdict for one bitcode blob, or None when it could not be read this time."""
    text = disassemble(code)
    if text is None:
        return None
    try:
        return {'ok': True, **prove(text)}
    except Reject as why:
        return {'ok': False, 'why': str(why)}
    except (RecursionError, re.error, ValueError, KeyError, IndexError, TypeError) as err:
        return {'ok': False, 'why': 'analysis error ' + type(err).__name__}


# ---- state and lists ---------------------------------------------------------
# Everything above this line decides what a shader's digest and verdict are, and
# tool_digest() covers exactly that part. What follows only keeps the results.
def tool_digest():
    text = Path(__file__).read_bytes()
    return hashlib.sha256(text[:text.index(b'# ---- state and lists')]).hexdigest()


def kernels(root):
    for folder in ('Cache/ShaderCacheMetal', 'CachedHLSLShaders/Metal'):
        base = root / folder
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*')):
            if path.is_symlink() or not path.is_file():
                continue
            yield path


def fits(v):
    """Return whether this layout fits the limits of parseFacts in Fast.hpp.

    One unreadable line makes the module reject the entire list, so omit proven
    shaders with unusual layouts here instead.
    """
    grid, loads = list(v['grid']), [tuple(x) for x in v['loads']]
    return bool(
        re.fullmatch(r'[A-Za-z0-9_]{1,31}', v['name'])
        and 24 <= v['block'] <= 248 and v['block'] % 8 == 0
        and 4 <= v['slot_bytes'] <= 65535 and v['slot_bytes'] % 4 == 0
        and 4 <= v['id_offset'] <= 65535 and v['id_offset'] % 4 == 0
        and 4 <= v['count_offset'] <= 4092 and v['count_offset'] % 4 == 0
        and 0 < len(grid) <= 4 and len(set(grid)) == len(grid) and all(0 < e <= 63 and e not in (2, 4) for e in grid)
        and 0 < len(loads) <= 16 and (1, 4) in loads
        and all(0 <= t <= 2 and 0 <= e <= 63 and (t != 1 or (e not in (0, 2) and e not in grid)) for t, e in loads))


def load(state):
    """Load results from earlier runs only if this exact analyser produced them."""
    record = state / 'shaders.json'
    if record.is_file():
        try:
            loaded = json.loads(record.read_text())
            if loaded.get('family') == FAMILY and loaded.get('tool') == tool_digest():
                loaded.setdefault('shipped', {})
                return loaded
        except (ValueError, OSError):
            pass
    return {'files': {}, 'verdicts': {}, 'shipped': {}}


def store(state, known, record=True):
    """Write the allow-list, and the record behind it if the record has changed."""
    files, verdicts, shipped = known['files'], known['verdicts'], known['shipped']
    live = {v[2] for v in files.values() if v[2]}
    live.update(d for v in shipped.values() for d in v[2])
    accepted = {d for d in live if verdicts.get(d, {}).get('ok') and fits(verdicts[d])}
    proven = sorted(accepted)
    refused = sorted(d for d in live if d in verdicts and d not in accepted)
    state.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The refused ones are listed as well. The module skips them.
    text = (FAMILY + '\n' + ''.join(allow_line(d, verdicts[d]) for d in proven)
            + ''.join('- %s\n' % d for d in refused))
    allow = state / 'independent.allow'
    wanted = [(allow, text)] if not allow.is_file() or allow.read_text() != text else []
    if record:
        wanted.insert(0, (state / 'shaders.json', json.dumps(dict(
            family=FAMILY, tool=tool_digest(), files=files, verdicts=verdicts, shipped=shipped), indent=1) + '\n'))
    for path, content in wanted:
        with tempfile.NamedTemporaryFile('w', dir=state, delete=False) as out:
            out.write(content)
        os.replace(out.name, path)
    return dict(kernels=len(live), proven=len(proven), allow=str(allow))


def tag(path):
    stamp = path.stat()
    return [stamp.st_size, stamp.st_mtime_ns]


def update(root, state, seconds=None, log=print):
    """Analyse unseen cache files and rewrite the allow-list.

    With a time limit, remaining new shaders wait for the next call. Until then,
    the module keeps them in their original order. Shipped bundles are not read
    here; they are only counted when they no longer match what scan() last saw.
    """
    deadline = None if seconds is None else time.monotonic() + seconds
    known = load(state)
    files, verdicts = known['files'], known['verdicts']
    fresh = waiting = 0
    changed = not (state / 'shaders.json').is_file()
    usable = LLVM_DIS.is_file()
    seen = set()
    for path in kernels(root):
        key = str(path.relative_to(root))
        seen.add(key)
        mark = tag(path)
        if files.get(key, [None, None, None])[:2] == mark:
            continue
        data = path.read_bytes()
        code = bitcode(data) if KERNEL in data else None
        digest = hashlib.sha256(code).hexdigest() if code else None
        if digest and digest not in verdicts:
            if not usable or (deadline is not None and time.monotonic() > deadline):
                waiting += 1
                continue
            verdict = judge(code)
            if verdict is None:
                waiting += 1
                continue
            verdicts[digest] = verdict
            fresh += 1
        files[key] = mark + [digest]
        changed = True
    for key in set(files) - seen:
        del files[key]
        changed = True
    if waiting and not usable:
        log('llvm-dis not found. New shaders stay serial.')
    stale = sum(known['shipped'].get(str(p.relative_to(root)), [None, None])[:2] != tag(p)
                for p in bundles.shipped(root))
    return dict(store(state, known, changed), new=fresh, waiting=waiting, stale=stale)


def roomy(code):
    """Run judge() on a thread with enough stack for the checker's recursion."""
    sys.setrecursionlimit(100000)
    threading.stack_size(512 * 1024 * 1024)
    result = []
    worker = threading.Thread(target=lambda: result.append(judge(code)))
    worker.start()
    worker.join()
    return result[0] if result else None


SEEN = frozenset()
DECODE = None


def prepare(digests, state):
    """Initialize each scan() worker with judged digests and the decoder."""
    global SEEN, DECODE
    SEEN, DECODE = digests, bundles.decoder(Path(state))


def opened(name):
    """Read one bundle and return its kernel digests and any new verdicts."""
    try:
        data = bundles.unpack(DECODE, Path(name).read_bytes())
    except (OSError, ValueError) as err:
        return name, None, str(err)
    found = {}
    for library in bundles.libraries(data):
        code = bitcode(library) if KERNEL in library else None
        if code:
            found.setdefault(hashlib.sha256(code).hexdigest(), code)
    return name, sorted(found), {d: roomy(c) for d, c in found.items() if d not in SEEN}


def scan(root, state, jobs=4, log=print):
    """Read the shipped shader bundles and judge every kernel not seen before.

    Bundles that have not changed since the last complete pass are skipped, so
    an interrupted run can simply be started again.
    """
    if bundles.decoder(state) is None:
        raise RuntimeError('No Oodle decoder. See bundles.py.')
    if not LLVM_DIS.is_file():
        raise RuntimeError('llvm-dis not found.')
    known = load(state)
    verdicts, shipped = known['verdicts'], known['shipped']
    paths = bundles.shipped(root)
    for key in set(shipped) - {str(p.relative_to(root)) for p in paths}:
        del shipped[key]
    marks = {str(p): tag(p) for p in paths}
    todo = [name for name, mark in marks.items() if shipped.get(str(Path(name).relative_to(root)), [None, None])[:2] != mark]
    read = fresh = failed = 0
    saved = time.monotonic()
    with multiprocessing.get_context('spawn').Pool(jobs, prepare, (frozenset(verdicts), str(state))) as pool:
        for name, digests, judged in pool.imap_unordered(opened, todo):
            key = str(Path(name).relative_to(root))
            read += 1
            if digests is None:
                log('  not read %s: %s' % (key, judged))
                failed += 1
                continue
            for digest, verdict in judged.items():
                if verdict is not None and digest not in verdicts:
                    verdicts[digest] = verdict
                    fresh += 1
            if all(d in verdicts for d in digests):
                shipped[key] = marks[name] + [digests]
            else:
                failed += 1
            if time.monotonic() - saved > 60:
                store(state, known)
                saved = time.monotonic()
                log('  bundles %d of %d, new shaders %d' % (read, len(todo), fresh))
    return dict(store(state, known), bundles=len(paths), read=read, new=fresh, failed=failed)


def allow_line(digest, v):
    """Return one allow-list line: hash, kernel, and layout the Metal module may rely on."""
    return '{} {} {} {} {} {} {} {} {}\n'.format(
        digest, v['name'], v['block'], v['slot_bytes'], v['id_offset'], v['count_offset'], int(v['index']),
        ','.join(map(str, v['grid'])), ','.join('%d:%d' % tuple(x) for x in v['loads']))


def game_folder(state, home=None):
    """Find the installed game near these files or in the default Steam library."""
    home = Path.home() if home is None else Path(home)
    for folder in (state.parent, home / 'Library/Application Support/Steam/steamapps/common/Path of Exile 2'):
        if (folder / 'PathOfExileClient.app').is_dir():
            return folder
    return None


def main(argv):
    # Write the list and its backing record next to these files, where the
    # library reads the list.
    state = Path(__file__).resolve().parent
    if argv[:1] == ['--prove']:
        for name in argv[1:]:
            try:
                print(name, prove(Path(name).read_text()))
            except Reject as why:
                print(name, 'REJECT', why)
        return 0
    base = game_folder(state)
    if base is None:
        print('Path of Exile 2 was not found, neither around this folder nor in the default Steam library.')
        return 1
    seconds = None
    if argv[:1] == ['--shipped'] and (len(argv) == 1 or (len(argv) == 3 and argv[1] == '--jobs' and argv[2].isdigit())):
        try:
            found = scan(base, state, max(1, int(argv[2])) if len(argv) == 3 else 4)
        except RuntimeError as err:
            print(err)
            return 1
        print('Shader bundles {bundles}, read again {read}, failed {failed}. Compute shaders {kernels}, '
              'proven independent {proven}, new {new}.'.format(**found))
        return int(found['failed'] > 0)
    if len(argv) == 3 and argv[:2] == ['--update', '--seconds'] and argv[2].isdigit():
        seconds = int(argv[2])
    elif argv not in ([], ['--update']):
        return 2
    summary = update(base, state, seconds)
    print('Compute shaders {kernels}, proven independent {proven}, new {new}, '
          'waiting {waiting}{more}.'.format(more=', changed game bundles %d (run shaders.py --shipped)'
                                           % summary['stale'] if summary['stale'] else '', **summary))
    if seconds is None:
        rejected = json.loads((state / 'shaders.json').read_text())['verdicts']
        for digest, verdict in sorted(rejected.items()):
            if not verdict['ok']:
                print('  refused', digest[:12], verdict['why'])
    return 0


if __name__ == '__main__':
    os.umask(0o077)
    # The checker recurses along long expression chains. Give it room on a
    # thread of its own instead of risking the interpreter's main stack.
    sys.setrecursionlimit(100000)
    threading.stack_size(512 * 1024 * 1024)
    result = []
    worker = threading.Thread(target=lambda: result.append(main(sys.argv[1:])))
    worker.start()
    worker.join()
    sys.exit(result[0] if result else 1)
