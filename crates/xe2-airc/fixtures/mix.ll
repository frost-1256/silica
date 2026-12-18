source_filename = "mix"
target triple = "air64-apple-macosx15.0.0"
declare <4 x float> @air.fma.v4f32(<4 x float>, <4 x float>, <4 x float>)
define <4 x float> @mix(<4 x float> %a, <4 x float> %b) {
  %sum = fadd <4 x float> %a, %b
  %prod = fmul <4 x float> %a, %b
  %col = call <4 x float> @air.fma.v4f32(<4 x float> %sum, <4 x float> %prod, <4 x float> %a)
  ret <4 x float> %col
}
