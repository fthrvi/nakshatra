package main

import (
	"context"
	"encoding/json"
	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/peer"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p/core/network"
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

// Once a direct connection exists, the idle relayed (rendezvous) connection is closed so the relay
// settles the circuit at its real size instead of holding the full cap for the circuit's 6 h life.
func TestIdleRendezvousCircuitIsClosedOnceDirectAndSettles(t *testing.T) {
	testAllowLoopbackDirectDials = true
	defer func() { testAllowLoopbackDirectDials = false }()
	cfg := defaultRelayServerConfig()
	cfg.statePath = filepath.Join(t.TempDir(), "relay-state.json")
	a, b, _ := relayTestHostsWithConfig(t, cfg, true)
	if relayedConn(a, b.ID()) == nil {
		t.Fatal("setup: no relayed connection")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	// The hole punch succeeded: a direct connection now exists alongside the relayed one.
	a.Peerstore().AddAddrs(b.ID(), b.Addrs(), time.Hour)
	if _, err := a.Network().DialPeer(network.WithForceDirectDial(ctx, "test"), b.ID()); err != nil {
		t.Fatal(err)
	}
	if directConn(a, b.ID()) == nil {
		t.Fatal("setup: no direct connection")
	}
	if err := waitDirect(ctx, a, b.ID(), nil, nil); err != nil {
		t.Fatal(err)
	}
	charge := cfg.circuitBytes * 2
	deadline := time.Now().Add(5 * time.Second)
	for {
		raw, _ := os.ReadFile(cfg.statePath)
		var st relayBudgetState
		_ = json.Unmarshal(raw, &st)
		var used int64 = -1
		if u := st.Days[st.MaxDay]; u != nil {
			used = u.Peers[a.ID().String()].Bytes
		}
		if relayedConn(a, b.ID()) == nil && used >= 0 && used < charge {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("rendezvous circuit still open/held: relayed=%v used=%d", relayedConn(a, b.ID()) != nil, used)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// Losing the relay connection (e.g. a relay restart, which forgets every reservation) re-reserves
// within seconds, not at the next half-TTL tick.
func TestRelayReservationRenewsSoonAfterRelayDisconnect(t *testing.T) {
	_, b, relayInfo := relayTestHosts(t, 1<<20, false)
	go renewRelayReservation(b, relayInfo, time.Now().Add(time.Hour))
	time.Sleep(100 * time.Millisecond) // let the notifier register
	for _, c := range b.Network().ConnsToPeer(relayInfo.ID) {
		_ = c.Close()
	}
	deadline := time.Now().Add(relayReconnectDelay + 5*time.Second)
	for len(b.Network().ConnsToPeer(relayInfo.ID)) == 0 {
		if time.Now().After(deadline) {
			t.Fatal("did not reconnect/re-reserve to the relay soon after losing it")
		}
		time.Sleep(50 * time.Millisecond)
	}
}

// One household or campus NAT shares a public IP. go-libp2p's default (8 per IPv4) made the relay
// refuse the 9th sidecar from our house before any identity check (2026-12-09). The relay host now
// accepts connsPerIP from one address, and still refuses beyond it.
func TestRelayAcceptsConfiguredConnectionsPerIP(t *testing.T) {
	// 12 stays inside go-libp2p's separate per-IP connection RATE limit (burst 16), which is kept.
	const limit = 12
	rm, err := relayResourceManager(limit)
	if err != nil {
		t.Fatal(err)
	}
	defer rm.Close()
	addr := multiaddr.StringCast("/ip4/198.51.100.7/udp/4001/quic-v1")
	var scopes []network.ConnManagementScope
	defer func() {
		for _, s := range scopes {
			s.Done()
		}
	}()
	for i := 0; i < limit; i++ { // the old default refused the 9th
		s, err := rm.OpenConnection(network.DirInbound, true, addr)
		if err != nil {
			t.Fatalf("connection %d from one IP refused: %v", i+1, err)
		}
		scopes = append(scopes, s)
	}
	s, err := rm.OpenConnection(network.DirInbound, true, addr)
	if err == nil {
		s.Done()
		t.Fatalf("connection %d from one IP should be refused", limit+1)
	}
	if !strings.Contains(err.Error(), "per ip limit") {
		t.Fatalf("refused for the wrong reason: %v", err)
	}
	if defaultRelayConnsPerIP < 32 {
		t.Fatalf("default per-IP limit %d is too low for a household/campus NAT", defaultRelayConnsPerIP)
	}
}

// An admitted peer opening empty circuits to someone else must not spend that someone's budget: the
// floor is the opener's, the destination pays only for bytes actually relayed (review finding 12-09:
// before, any peer could drain another's 2 GiB/day at 1 MiB per empty circuit).
func TestRelayFloorIsChargedToTheOpenerOnly(t *testing.T) {
	g := testRelayGuard(t, defaultRelayServerConfig())
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	g.now = func() time.Time { return now }
	src, dest := testPeerID(t), testPeerID(t)
	addr := multiaddr.StringCast("/ip4/192.0.2.1/tcp/1")
	day := now.Format("2006-01-02")

	for i := 0; i < 50; i++ {
		now = now.Add(2 * time.Second)
		tok, ok := g.AdmitConnect(src, addr, dest)
		if !ok {
			t.Fatalf("circuit %d refused", i+1)
		}
		g.ConnectEstablished(tok)
		if got := g.state.Days[day].Peers[dest.String()].Bytes; got != g.circuitCharge {
			t.Fatalf("while open the destination still holds the cap: %d", got)
		}
		g.ConnectClosedWithBytes(tok, time.Second, 0)
	}
	if got := g.state.Days[day].Peers[dest.String()].Bytes; got != 0 {
		t.Fatalf("destination charged %d for 50 empty circuits it never opened", got)
	}
	if got := g.state.Days[day].Peers[src.String()].Bytes; got != 50*relayCircuitFloorBytes {
		t.Fatalf("opener should pay the floor per circuit: %d", got)
	}

	// Real traffic is still charged to both ends.
	now = now.Add(2 * time.Second)
	tok, _ := g.AdmitConnect(src, addr, dest)
	g.ConnectEstablished(tok)
	g.ConnectClosedWithBytes(tok, time.Second, 5<<20)
	if got := g.state.Days[day].Peers[dest.String()].Bytes; got != 5<<20 {
		t.Fatalf("destination should pay real relayed bytes: %d", got)
	}
}

// Review 12-09: with a configured circuit cap smaller than the floor, the destination must still be
// refunded in full for an empty circuit it did not open.
func TestRelayFloorOpenerOnlyWithSmallCircuitCap(t *testing.T) {
	cfg := defaultRelayServerConfig()
	cfg.circuitBytes = 400 << 10 // 2x = 800 KiB < 1 MiB floor
	g := testRelayGuard(t, cfg)
	now := time.Date(2026, 12, 10, 12, 0, 0, 0, time.UTC)
	g.now = func() time.Time { return now }
	src, dest := testPeerID(t), testPeerID(t)
	day := now.Format("2006-01-02")
	tok, ok := g.AdmitConnect(src, multiaddr.StringCast("/ip4/192.0.2.1/tcp/1"), dest)
	if !ok {
		t.Fatal("circuit refused")
	}
	g.ConnectEstablished(tok)
	g.ConnectClosedWithBytes(tok, time.Second, 0)
	if got := g.state.Days[day].Peers[dest.String()].Bytes; got != 0 {
		t.Fatalf("destination charged %d for an empty circuit it did not open", got)
	}
	if got := g.state.Days[day].Peers[src.String()].Bytes; got != g.circuitCharge {
		t.Fatalf("opener should pay min(floor, cap) = %d, got %d", g.circuitCharge, got)
	}
}

// Review 12-09: closing the forward manager releases the connection-manager protection it added.
func TestForwardManagerCloseUnprotectsPeers(t *testing.T) {
	testAllowLoopbackDirectDials = true
	defer func() { testAllowLoopbackDirectDials = false }()
	priv, _, err := crypto.GenerateEd25519Key(nil)
	if err != nil {
		t.Fatal(err)
	}
	h, err := newHost(priv, "/ip4/127.0.0.1/tcp/0", natOpts{})
	if err != nil {
		t.Fatal(err)
	}
	defer h.Close()
	priv2, _, err := crypto.GenerateEd25519Key(nil)
	if err != nil {
		t.Fatal(err)
	}
	b, err := newHost(priv2, "/ip4/127.0.0.1/tcp/0", natOpts{})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
	if err := h.Connect(context.Background(), peer.AddrInfo{ID: b.ID(), Addrs: b.Addrs()}); err != nil {
		t.Fatal(err)
	}
	m := newForwardManager(h, nil, time.Second, nil, false)
	p := b.ID()
	if _, err := m.prepareCold(p); err != nil {
		t.Fatal(err)
	}
	if !h.ConnManager().IsProtected(p, forwardProtectTag) {
		t.Fatal("forwarded peer should be protected while the forward exists")
	}
	m.close()
	if h.ConnManager().IsProtected(p, forwardProtectTag) {
		t.Fatal("forwarded peer still protected after the manager closed")
	}
}
