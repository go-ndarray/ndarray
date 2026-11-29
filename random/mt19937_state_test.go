package random

import (
	"math"
	"testing"
)

// TestMT19937SetStateRefusesPosOutOfRange: a Pos outside [0, 624] used to be
// stored as given, and the next Uint32 indexed the 624-word key at -1 or 625
// (reported by go-embedded-r while binding R's RNG). It is refused now, the
// generator keeps its previous state, and the legacy RandomState passes the
// error on.
func TestMT19937SetStateRefusesPosOutOfRange(t *testing.T) {
	for _, pos := range []int{-1, -624, mtN + 1, math.MaxInt, math.MinInt} {
		m := NewMT19937(1)
		want := m.State()
		if err := m.SetState(MT19937State{Key: want.Key, Pos: pos}); err == nil {
			t.Errorf("Pos %d accepted", pos)
			continue // a draw from the accepted state would index out of range
		}
		if got := m.State(); got != want {
			t.Errorf("Pos %d: the refused state changed the generator", pos)
			continue
		}
		m.Uint32() // the state is still the valid one

		r := NewRandomState(1)
		st, err := r.GetState()
		if err != nil {
			t.Fatal(err)
		}
		before := st
		st.Pos = pos
		st.HasGauss, st.Gauss = !st.HasGauss, 0.25 // must not land either
		if err := r.SetState(st); err == nil {
			t.Errorf("RandomState: Pos %d accepted", pos)
			continue
		}
		after, err := r.GetState()
		if err != nil {
			t.Fatal(err)
		}
		if after != before {
			t.Errorf("RandomState: Pos %d refused but the state changed", pos)
		}
	}
}

// TestMT19937SetStateAcceptsBothEnds: 0 (the whole key unused) and 624 (key
// used up, regenerate on the next draw) are both valid, and each continues
// the stream exactly as the generator it was taken from.
func TestMT19937SetStateAcceptsBothEnds(t *testing.T) {
	src := NewMT19937(7)
	seen := map[int]bool{}
	for i := 0; i < 2*mtN; i++ {
		if i == mtN/2 {
			src.gen() // a fresh key with pos 0, which no draw ever leaves visible
		}
		s := src.State()
		if s.Pos == 0 || s.Pos == mtN {
			seen[s.Pos] = true
			m := NewMT19937(0)
			if err := m.SetState(s); err != nil {
				t.Fatalf("Pos %d refused: %v", s.Pos, err)
			}
			c := &MT19937{key: src.key, pos: src.pos}
			for j := 0; j < 3; j++ {
				if a, b := m.Uint32(), c.Uint32(); a != b {
					t.Fatalf("Pos %d draw %d: %d != %d", s.Pos, j, a, b)
				}
			}
		}
		src.Uint32()
	}
	if !seen[0] || !seen[mtN] {
		t.Fatalf("both ends were not exercised: %v", seen)
	}
}

// FuzzMT19937SetState: whatever Pos and key words are given, SetState either
// refuses or leaves a generator that draws, jumps and draws again without
// panicking.
func FuzzMT19937SetState(f *testing.F) {
	for _, p := range []int{-1, 0, 1, mtN - 1, mtN, mtN + 1, math.MinInt, math.MaxInt} {
		f.Add(p, uint32(5489))
	}
	f.Fuzz(func(t *testing.T, pos int, word uint32) {
		var s MT19937State
		for i := range s.Key {
			s.Key[i] = word + uint32(i)
		}
		s.Pos = pos
		m := NewMT19937(1)
		if err := m.SetState(s); err != nil {
			if pos >= 0 && pos <= mtN {
				t.Fatalf("valid Pos %d refused: %v", pos, err)
			}
			return
		}
		if pos < 0 || pos > mtN {
			t.Fatalf("Pos %d accepted", pos)
		}
		m.Uint32()
		m.Jumped(1).Uint32()
	})
}
