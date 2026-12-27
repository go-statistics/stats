package stats

import (
	"math"

	"github.com/go-numerics/special"
	"github.com/go-numerics/special/dd"
)

// Arguments whose square, or product with a parameter, overflows.

// Above tBig Student's t leaves t², which overflows from 1.34e154, behind;
// above rBig the ratio |t|/√ν is large enough for the leading term of the
// tail.
const (
	tBig = 1e154
	rBig = 1e150
)

// tRatio returns |t|/√ν.
func tRatio(t, nu float64) float64 { return math.Abs(t) / math.Sqrt(nu) }

// log1pSquare returns log(1 + t²/ν) as a double-double for |t| > tBig.
func log1pSquare(t, nu float64) dd.DD {
	s := tRatio(t, nu)
	if s <= 1e8 {
		return log1pDD(dd.F(s * s))
	}
	l := dd.Sub(dd.MulF(dd.Log(math.Abs(t)), 2), dd.Log(nu))
	return dd.AddF(l, 1/s/s)
}

// tLogFarTail returns log P(T < -|t|) where t²/ν > 1e300: with w = ν/(ν+t²)
// and a = ν/2, I_w(a, 1/2) = w^a/(a B(a, 1/2)) to relative order w, and the
// tail is half of it.
func tLogFarTail(t, nu float64) dd.DD {
	a := nu / 2
	lw := dd.Sub(dd.Log(nu), dd.MulF(dd.Log(math.Abs(t)), 2))
	if math.IsInf(lw.Hi*a, 0) {
		return dd.DD{Hi: math.Inf(-1)}
	}
	l := dd.Sub(dd.MulF(lw, a), dd.Log(a))
	return dd.Sub(dd.AddF(l, -special.LogBeta(a, 0.5)), ln2DD)
}

// fBig is where the F distribution takes n/(m·x) instead of m·x/(n + m·x).
const fBig = 1e300

// ratio returns r = n/(m·x), for m·x or n + m·x near the overflow.
func (s fStd) ratio(x float64) dd.DD {
	if x >= 1 {
		return dd.Div(dd.DivF(dd.F(s.n), x), dd.F(s.m))
	}
	return dd.DivF(dd.Div(dd.F(s.n), dd.F(s.m)), x)
}

// farLogPDF is the log density written in r = n/(m·x), exact for every x:
// (n/2) log(n/(m·x)) - ((m+n)/2) log(1+r) - log B(m/2, n/2) - log x.
func (s fStd) farLogPDF(x float64) float64 {
	r := s.ratio(x)
	lx := dd.Log(x)
	lr := dd.Sub(dd.Sub(dd.Log(s.n), dd.Log(s.m)), lx)
	l := dd.Sub(dd.MulF(lr, s.n/2), dd.MulF(log1pDD(r), s.m/2+s.n/2))
	return dd.Sub(dd.AddF(l, -special.LogBeta(s.m/2, s.n/2)), lx).Float()
}

// farLogSF returns the leading term of the log upper tail,
// I_w(n/2, m/2) = w^(n/2)/((n/2) B) to relative order (m+n)·w; ok is false
// where that order is not below the rounding.
func (s fStd) farLogSF(x float64) (l float64, ok bool) {
	if (s.m+s.n)*s.ratio(x).Hi >= 0x1p-55 {
		return 0, false
	}
	lx := dd.Log(x)
	lr := dd.Sub(dd.Sub(dd.Log(s.n), dd.Log(s.m)), lx)
	v := dd.Sub(dd.MulF(lr, s.n/2), dd.Log(s.n/2))
	return dd.AddF(v, -special.LogBeta(s.m/2, s.n/2)).Float(), true
}
