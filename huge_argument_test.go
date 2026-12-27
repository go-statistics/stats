package stats

import (
	"math"
	"testing"

	"github.com/go-numerics/special"
)

// Arguments whose square (or product with a parameter) overflows: every
// method returns the limit, or the finite value of the leading asymptotic
// term, whose relative correction there is below 1e-290. Bound: 4 ulp.

func ulpsOff(got, want float64) float64 {
	if got == want {
		return 0
	}
	if math.IsNaN(got) || math.IsInf(got, 0) || math.IsInf(want, 0) {
		return math.Inf(1)
	}
	a := math.Abs(want)
	return math.Abs(got-want) / (math.Nextafter(a, math.Inf(1)) - a)
}

func wantULP(t *testing.T, what string, x, got, want float64) {
	t.Helper()
	if e := ulpsOff(got, want); e > 4 {
		t.Errorf("%s at %g = %.17g, want %.17g (%g ulp)", what, x, got, want, e)
	}
}

func TestHugeArgumentStudentT(t *testing.T) {
	// log c(ν), c the density's constant.
	logC := map[float64]float64{
		1:   -math.Log(math.Pi),
		2:   -1.5 * math.Ln2,
		5:   math.Log(8 / (3 * math.Pi * math.Sqrt(5))),
		1e6: -0.5*math.Log(2*math.Pi) - 0.25e-6, // Γ ratio: -1/(4ν)
	}
	for nu, lc := range logC {
		d := StudentT{Df: nu, Scale: 1}
		for _, x := range []float64{1.1e150 * math.Sqrt(nu), 1e155 * math.Sqrt(nu), 1e200 * math.Sqrt(nu), 1e300} {
			lx := math.Log(x)
			lp := lc + (nu+1)/2*math.Log(nu) - (nu+1)*lx
			ls := lc + (nu-1)/2*math.Log(nu) - nu*lx
			wantULP(t, "LogPDF", x, d.LogPDF(x), lp)
			wantULP(t, "LogSF", x, d.LogSF(x), ls)
			wantULP(t, "LogCDF", -x, d.LogCDF(-x), ls)
			// exp amplifies the rounding of the oracle's logarithm
			for _, c := range []struct{ got, log float64 }{
				{d.PDF(x), lp}, {d.SF(x), ls}, {d.CDF(-x), ls},
			} {
				want := math.Exp(c.log)
				if math.Abs(c.got-want) > 1e-12*want+1e-320 {
					t.Errorf("ν=%g t=%g: %g, want %g", nu, x, c.got, want)
				}
			}
			if got := d.CDF(x); got != 1-d.SF(x) {
				t.Errorf("ν=%g CDF(%g) = %g", nu, x, got)
			}
			if got := d.LogCDF(x); got != -d.SF(x) {
				t.Errorf("ν=%g LogCDF(%g) = %g", nu, x, got)
			}
		}
		big := math.MaxFloat64
		for _, v := range []float64{d.PDF(big), d.SF(big), d.LogSF(big), d.LogPDF(big), d.CDF(-big)} {
			if math.IsNaN(v) {
				t.Errorf("ν=%g: NaN at MaxFloat64", nu)
			}
		}
	}
}

func TestHugeArgumentF(t *testing.T) {
	for _, p := range [][2]float64{{5, 9}, {1, 1}, {4, 0.5}} {
		m, n := p[0], p[1]
		d := F{Dfn: m, Dfd: n, Scale: 1}
		for _, x := range []float64{1e301, 1e308, math.MaxFloat64} {
			lp := n/2*math.Log(n/m) - special.LogBeta(m/2, n/2) - (n/2+1)*math.Log(x)
			wantULP(t, "F LogPDF", x, d.LogPDF(x), lp)
			wantULP(t, "F LogSF", x, d.LogSF(x), lp+math.Log(x)-math.Log(n/2))
			for _, v := range []float64{d.PDF(x), d.CDF(x), d.SF(x), d.LogCDF(x)} {
				if math.IsNaN(v) {
					t.Errorf("F(%g,%g): NaN at %g", m, n, x)
				}
			}
		}
	}
}

func TestHugeArgumentSquare(t *testing.T) {
	// x² overflows while x²/2 does not.
	for _, x := range []float64{1.4e154, 1.6e154, 1.89e154} {
		h := -(x / 2) * x
		wantULP(t, "Normal LogPDF", x, Normal{Scale: 1}.LogPDF(x), h)
		wantULP(t, "HalfNormal LogPDF", x, HalfNormal{Scale: 1}.LogPDF(x), h)
		wantULP(t, "HalfNormal LogSF", x, HalfNormal{Scale: 1}.LogSF(x), h)
		wantULP(t, "Rayleigh LogPDF", x, Rayleigh{Scale: 1}.LogPDF(x), h)
		wantULP(t, "Rayleigh LogSF", x, Rayleigh{Scale: 1}.LogSF(x), h)
		if v := (Normal{Scale: 1}).PDF(x); v != 0 {
			t.Errorf("Normal PDF(%g) = %g", x, v)
		}
	}
	for _, x := range []float64{1.9e154, 1e200, math.MaxFloat64} {
		for _, v := range []float64{
			Normal{Scale: 1}.LogPDF(x), HalfNormal{Scale: 1}.LogPDF(x), HalfNormal{Scale: 1}.LogSF(x),
			Rayleigh{Scale: 1}.LogPDF(x), Rayleigh{Scale: 1}.LogSF(x),
		} {
			if !math.IsInf(v, -1) {
				t.Errorf("at %g: %g, want -Inf", x, v)
			}
		}
	}
}

func TestCauchyQuantileOfSubnormal(t *testing.T) {
	c := Cauchy{Scale: 1}
	for _, p := range []float64{5e-324, 1e-310} {
		if v := c.PPF(p); !math.IsInf(v, -1) {
			t.Errorf("PPF(%g) = %g", p, v)
		}
		if v := c.ISF(p); !math.IsInf(v, 1) {
			t.Errorf("ISF(%g) = %g", p, v)
		}
	}
}

// The parameters at the edges of the far-argument forms.
func TestHugeArgumentEdges(t *testing.T) {
	// (ν/2) log(ν/t²) overflows: the tail is below every float64.
	s := StudentT{Df: 1e306, Scale: 1}
	if v := s.LogSF(1e307); !math.IsInf(v, -1) {
		t.Errorf("LogSF = %g, want -Inf", v)
	}
	// n/m overflows while n/x/m does not.
	wantULP(t, "F ratio", 1e20, fStd{m: 1e-10, n: 1e300}.ratio(1e20).Hi, 1e290)
	// t² overflows while t²/ν = 12.1 does not: log(1 + t²/ν) is needed whole.
	nu, x1 := 1e307, 1.1e154
	wantULP(t, "StudentT LogPDF huge ν", x1, StudentT{Df: nu, Scale: 1}.LogPDF(x1), -nu/2*math.Log1p(x1/nu*x1))
	// n/(m·x) = 4e-318 is subnormal; the density needs its logarithm.
	m, n, x := 1e10, 4.0, 1e308
	want := n/2*math.Log(n/m) - special.LogBeta(m/2, n/2) - (n/2+1)*math.Log(x)
	wantULP(t, "F LogPDF subnormal ratio", x, F{Dfn: m, Dfd: n, Scale: 1}.LogPDF(x), want)
	// (m+n)·n/(m·x) = 0.1: the leading term of the upper tail is not enough.
	if l, ok := (fStd{m: 1, n: 1e150}).farLogSF(1e301); ok {
		t.Errorf("farLogSF = %g, want none", l)
	}
}

func FuzzHugeArgument(f *testing.F) {
	f.Add(1e155, 5.0, 9.0)
	f.Add(math.MaxFloat64, 0.01, 1e300)
	f.Add(1.5e154, 1e6, 2.0)
	f.Fuzz(func(t *testing.T, x, a, b float64) {
		// Shapes in the range the incomplete beta function is stated for.
		if !(x > 1e150) || !(a >= 0.01 && a <= 1e6) || !(b >= 0.01 && b <= 1e6) {
			return
		}
		s, fd := StudentT{Df: a, Scale: 1}, F{Dfn: a, Dfd: b, Scale: 1}
		for _, v := range []float64{
			s.PDF(x), s.LogPDF(x), s.CDF(x), s.LogCDF(x), s.SF(x), s.LogSF(x), s.LogCDF(-x), s.CDF(-x),
			fd.PDF(x), fd.LogPDF(x), fd.CDF(x), fd.LogCDF(x), fd.SF(x), fd.LogSF(x),
			Normal{Scale: 1}.LogPDF(x), HalfNormal{Scale: 1}.LogSF(x), Rayleigh{Scale: 1}.LogPDF(x),
		} {
			if math.IsNaN(v) {
				t.Fatalf("NaN at x=%g a=%g b=%g", x, a, b)
			}
		}
	})
}
