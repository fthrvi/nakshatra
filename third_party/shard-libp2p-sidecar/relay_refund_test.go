package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/multiformats/go-multiaddr"
)

// A rendezvous circuit (DCUtR hole punch) relays a few KB. It is held at the full cap while open, then
// settled at max(actual, floor) when it closes, so a peer is no longer limited to ~16 rendezvous per
// day (2026-12-09: the hub hit its 2 GiB/day budget on ~16 few-KB circuits).
func TestRelayCircuitIsSettledAtActualBytesOnClose(t *testing.T) {
	cfg := defaultRelayServerConfig() // 64 MiB circuits, 2 GiB/peer/day
	g := testRelayGuard(t, cfg)
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	g.now = func() time.Time { return now }
	src, dest := testPeerID(t), testPeerID(t)
	addr := multiaddr.StringCast("/ip4/192.0.2.1/tcp/1")
	day := now.Format("2006-01-02")

	token, ok := g.AdmitConnect(src, addr, dest)
	if !ok {
		t.Fatal("first circuit refused")
	}
	g.ConnectEstablished(token)
	if got := g.state.Days[day].Peers[src.String()].Bytes; got != g.circuitCharge {
		t.Fatalf("while open the circuit must hold its full cap: %d", got)
	}
	g.ConnectClosedWithBytes(token, time.Second, 6000) // a hole punch
	if got := g.state.Days[day].Peers[src.String()].Bytes; got != relayCircuitFloorBytes {
		t.Fatalf("closed rendezvous should cost the floor (%d), got %d", relayCircuitFloorBytes, got)
	}
	if got := g.state.Days[day].GlobalBytes; got != relayCircuitFloorBytes {
		t.Fatalf("global usage should be settled too, got %d", got)
	}

	// Far more than 16 rendezvous in a day now fit the same per-peer budget.
	for i := 0; i < 200; i++ {
		now = now.Add(2 * time.Second) // stay inside the rate limiter
		tok, ok := g.AdmitConnect(src, addr, dest)
		if !ok {
			t.Fatalf("rendezvous %d refused; usage=%d", i+2, g.state.Days[day].Peers[src.String()].Bytes)
		}
		g.ConnectEstablished(tok)
		g.ConnectClosedWithBytes(tok, time.Second, 4000)
	}
}

// Real traffic is charged at what it carried; the floor never lowers a large circuit's cost, and a
// circuit can never be charged more than its cap.
func TestRelayCircuitChargedAtRealTrafficAndNeverAboveCap(t *testing.T) {
	cfg := defaultRelayServerConfig()
	g := testRelayGuard(t, cfg)
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	g.now = func() time.Time { return now }
	src, dest := testPeerID(t), testPeerID(t)
	addr := multiaddr.StringCast("/ip4/192.0.2.1/tcp/1")
	day := now.Format("2006-01-02")

	tok, _ := g.AdmitConnect(src, addr, dest)
	g.ConnectEstablished(tok)
	g.ConnectClosedWithBytes(tok, time.Second, 50<<20)
	if got := g.state.Days[day].Peers[dest.String()].Bytes; got != 50<<20 {
		t.Fatalf("50 MiB circuit charged %d", got)
	}
	now = now.Add(2 * time.Second)
	tok, _ = g.AdmitConnect(src, addr, dest)
	g.ConnectEstablished(tok)
	g.ConnectClosedWithBytes(tok, time.Second, 1<<40) // impossible over-report: no negative refund
	if got := g.state.Days[day].Peers[dest.String()].Bytes; got != 50<<20+g.circuitCharge {
		t.Fatalf("over-reported circuit charged %d, want capped at %d", got, 50<<20+g.circuitCharge)
	}
}

// End to end through the real relay fork: a circuit that only carries a connection handshake is
// settled near its real size when it closes, not at the 2×cap hold.
func TestLiveRelayCircuitSettlesAtRealBytes(t *testing.T) {
	cfg := defaultRelayServerConfig()
	cfg.statePath = filepath.Join(t.TempDir(), "relay-state.json")
	a, b, _ := relayTestHostsWithConfig(t, cfg, true)
	charge := cfg.circuitBytes * 2
	read := func() (int64, int64) {
		raw, err := os.ReadFile(cfg.statePath)
		if err != nil {
			return -1, -1
		}
		var st relayBudgetState
		if json.Unmarshal(raw, &st) != nil {
			return -1, -1
		}
		u := st.Days[st.MaxDay]
		if u == nil {
			return -1, -1
		}
		return u.Peers[a.ID().String()].Bytes, u.GlobalBytes
	}
	if held, _ := read(); held != charge {
		t.Fatalf("open circuit should hold the full cap %d, state shows %d", charge, held)
	}
	for _, c := range a.Network().ConnsToPeer(b.ID()) {
		_ = c.Close()
	}
	deadline := time.Now().Add(5 * time.Second)
	for {
		peerBytes, global := read()
		if peerBytes >= 0 && peerBytes < charge {
			if peerBytes != relayCircuitFloorBytes || global != relayCircuitFloorBytes {
				t.Fatalf("handshake-only circuit settled at peer=%d global=%d, want floor %d", peerBytes, global, relayCircuitFloorBytes)
			}
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("closed circuit was never settled: still %d", peerBytes)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
