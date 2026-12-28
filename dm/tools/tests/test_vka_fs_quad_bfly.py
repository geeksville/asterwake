"""vka_spv_fs_quad_bfly (dm/gfx/vk_android/vka_spv_quad.c): width-4 SHFL.BFLY calls in Fragment shaders become OpGroupNonUniformQuadSwap + FragCoord quad lanes."""
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path
import unittest

REPO = Path(__file__).resolve().parents[3]
SRC = REPO / 'dm/gfx/vk_android/vka_spv_quad.c'
MAIN = r'''
#include "vka_spvpatch.h"
#include <stdio.h>
#include <stdlib.h>
int main(int c, char **v) {
    FILE *f = fopen(v[1], "rb"); fseek(f, 0, SEEK_END); long n = ftell(f); rewind(f);
    uint32_t *w = malloc(n); if (fread(w, 1, n, f) != (size_t)n) return 2; fclose(f);
    size_t on = 0; int swaps = 0, lanes = 0; char err[256];
    uint32_t *o = vka_spv_fs_quad_bfly(w, n / 4, &on, &swaps, &lanes, err, sizeof err);
    if (!o) { if (err[0]) fprintf(stderr, "%s", err); free(w); return err[0] ? 4 : 3; }
    printf("%d %d\n", swaps, lanes);
    f = fopen(v[2], "wb"); fwrite(o, 4, on, f); fclose(f); free(o); free(w); return 0;
}
'''

OpCapability, OpGroupNonUniformShuffle, OpGroupNonUniformQuadSwap, CapQuad = 17, 345, 366, 68


def walk(data):
    w = struct.unpack(f'<{len(data) // 4}I', data); i = 5
    while i < len(w):
        yield w[i] & 0xffff, w[i + 1:i + (w[i] >> 16)]; i += w[i] >> 16


def asm(txt):
    spvas = shutil.which('spirv-as')
    if not spvas:
        raise unittest.SkipTest('no spirv-as')
    with tempfile.NamedTemporaryFile(suffix='.spv') as f:
        subprocess.run([spvas, '--target-env', 'vulkan1.1', '-', '-o', f.name], input=txt.encode(), check=True)
        return Path(f.name).read_bytes()


FRAG_TEMPLATE = """
OpCapability Shader
OpCapability GroupNonUniformBallot
OpCapability GroupNonUniformShuffle
OpMemoryModel Logical GLSL450
OpEntryPoint {model} %main "main" {ifaces}
{exec_mode}
{fc_dec}
OpDecorate %lane BuiltIn SubgroupLocalInvocationId
OpDecorate %lane Flat
{out_dec}
%void = OpTypeVoid
%fn_void = OpTypeFunction %void
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%f32 = OpTypeFloat 32
%bool = OpTypeBool
%v4f = OpTypeVector %f32 4
%ptr_in_u32 = OpTypePointer Input %u32
%ptr_in_v4f = OpTypePointer Input %v4f
%ptr_out_v4f = OpTypePointer {out_sc} %v4f
%ptr_fn_i32 = OpTypePointer Function %i32
%fn_bfly = OpTypeFunction %i32 %i32 %i32 %i32 %ptr_fn_i32
{fc_var}
%lane = OpVariable %ptr_in_u32 Input
%out = OpVariable %ptr_out_v4f {out_sc}
%u_3 = OpConstant %u32 3
%i_0 = OpConstant %i32 0
%i_1 = OpConstant %i32 1
%i_2 = OpConstant %i32 2
%i_8 = OpConstant %i32 8
%i_31 = OpConstant %i32 31
%i_96 = OpConstant %i32 96
%i_n1 = OpConstant %i32 -1
%i_clamp = OpConstant %i32 {clamp}
%main = OpFunction %void None %fn_void
%l0 = OpLabel
%v1 = OpVariable %ptr_fn_i32 Function
%v2 = OpVariable %ptr_fn_i32 Function
%rx = OpFunctionCall %i32 %bfly %i_1 %i_1 %i_clamp %v1
%ry = OpFunctionCall %i32 %bfly %i_2 %i_2 %i_clamp %v2
%lid = OpLoad %u32 %lane
%qid = OpBitwiseAnd %u32 %lid %u_3
%qf = OpConvertUToF %f32 %qid
%rxf = OpBitcast %f32 %rx
%ryf = OpBitcast %f32 %ry
%res = OpCompositeConstruct %v4f %rxf %ryf %qf %qf
OpStore %out %res
OpReturn
OpFunctionEnd
%bfly = OpFunction %i32 None %fn_bfly
%p_val = OpFunctionParameter %i32
%p_xor = OpFunctionParameter %i32
%p_cseg = OpFunctionParameter %i32
%p_valid = OpFunctionParameter %ptr_fn_i32
%bl = OpLabel
%c = OpBitwiseAnd %i32 %p_cseg %i_31
%s0 = OpShiftRightLogical %i32 %p_cseg %i_8
%s = OpBitwiseAnd %i32 %s0 %i_31
%l1 = OpLoad %u32 %lane
%l1i = OpBitcast %i32 %l1
%l31 = OpBitwiseAnd %i32 %l1i %i_31
%ix = OpBitwiseXor %i32 %l31 %p_xor
%hi = OpBitwiseAnd %i32 %l1i %i_96
%full = OpBitwiseOr %i32 %hi %ix
%fu = OpBitcast %u32 %full
%vf = OpBitcast %f32 %p_val
%sf = OpGroupNonUniformShuffle %f32 %u_3 %vf %fu
%si = OpBitcast %i32 %sf
OpStore %p_valid %i_n1
OpReturnValue %si
OpFunctionEnd
"""


def build_case(has_fc=True, clamp=7171, frag=True):
    return asm(FRAG_TEMPLATE.format(
        model='Fragment' if frag else 'GLCompute',
        ifaces=('%fc %lane %out' if has_fc else '%lane %out') if frag else '%lane',
        exec_mode='OpExecutionMode %main OriginUpperLeft' if frag else 'OpExecutionMode %main LocalSize 64 1 1',
        fc_dec='OpDecorate %fc BuiltIn FragCoord' if (frag and has_fc) else '',
        out_dec='OpDecorate %out Location 0' if frag else '',
        out_sc='Output' if frag else 'Private',
        fc_var='%fc = OpVariable %ptr_in_v4f Input' if (frag and has_fc) else '',
        clamp=clamp,
    ))


class FsQuadBflyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cc = shutil.which('cc') or shutil.which('clang')
        if not cc:
            raise unittest.SkipTest('no C compiler')
        cls.d = tempfile.TemporaryDirectory()
        d = Path(cls.d.name)
        (d / 'm.c').write_text(MAIN)
        r = subprocess.run([cc, '-std=c11', '-O1', '-Wall', '-Werror', '-I', str(SRC.parent), str(SRC), str(d / 'm.c'), '-o', str(d / 'qb')], capture_output=True, text=True)
        if r.returncode:
            raise AssertionError(r.stderr)
        cls.exe = d / 'qb'

    @classmethod
    def tearDownClass(cls):
        cls.d.cleanup()

    def run_pass(self, data):
        d = Path(self.d.name)
        (d / 'in.spv').write_bytes(data)
        r = subprocess.run([str(self.exe), str(d / 'in.spv'), str(d / 'out.spv')], capture_output=True, text=True)
        if r.returncode == 3:
            return None
        self.assertEqual(r.returncode, 0, r.stderr)
        swaps, lanes = [int(x) for x in r.stdout.split()]
        return swaps, lanes, (d / 'out.spv').read_bytes()

    def check_valid(self, data):
        val = shutil.which('spirv-val')
        if not val:
            return
        p = Path(self.d.name) / 'v.spv'
        p.write_bytes(data)
        r = subprocess.run([val, '--target-env', 'vulkan1.1', str(p)], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_rewrites_with_existing_fragcoord(self):
        inp = build_case(has_fc=True)
        self.check_valid(inp)
        res = self.run_pass(inp)
        self.assertIsNotNone(res)
        swaps, lanes, out = res
        self.assertEqual((swaps, lanes), (2, 1))
        self.check_valid(out)
        ops = [(op, tuple(a)) for op, a in walk(out)]
        self.assertIn((OpCapability, (CapQuad,)), ops)
        self.assertEqual(len([a for op, a in ops if op == OpGroupNonUniformQuadSwap]), 2)
        self.assertEqual(len([a for op, a in ops if op == OpGroupNonUniformShuffle]), 0)

    def test_rewrites_and_adds_missing_fragcoord(self):
        inp = build_case(has_fc=False)
        self.check_valid(inp)
        res = self.run_pass(inp)
        self.assertIsNotNone(res)
        swaps, lanes, out = res
        self.assertEqual((swaps, lanes), (2, 1))
        self.check_valid(out)

    def test_leaves_non_width4_or_compute_alone(self):
        for inp in (build_case(clamp=0x1f), build_case(frag=False)):
            self.check_valid(inp)
            self.assertIsNone(self.run_pass(inp))


if __name__ == '__main__':
    unittest.main()
