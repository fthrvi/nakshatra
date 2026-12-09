package main

import (
	"context"
	"strings"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p/core/peer"
)

// A reconnect to a peer whose direct address is already known must go direct WITHOUT opening a
// relay rendezvous circuit: each circuit is charged its full byte cap against the relay's per-peer
// daily budget (2026-12-09: the hub exhausted 2 GiB/day on ~16 few-KB rendezvous circuits).
func TestReconnectToKnownPeerSpendsNoRelayCircuit(t *testing.T) {
	testAllowLoopbackDirectDials = true
	defer func() { testAllowLoopbackDirectDials = false }()

	caller, server := newLoopbackHost(t), newLoopbackHost(t)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := caller.Connect(ctx, peer.AddrInfo{ID: server.ID(), Addrs: server.Addrs()}); err != nil {
		t.Fatal(err)
	}
	// The connection drops (restart / idle trim); the peerstore keeps the recently-seen address.
	for _, c := range caller.Network().ConnsToPeer(server.ID()) {
		_ = c.Close()
	}
	deadline := time.Now().Add(2 * time.Second)
	for directConn(caller, server.ID()) != nil && time.Now().Before(deadline) {
		time.Sleep(10 * time.Millisecond)
	}
	if directConn(caller, server.ID()) != nil {
		t.Fatal("setup: connection did not close")
	}

	// A live host standing in for the relay: a rendezvous attempt would connect to it.
	relayHost := newLoopbackHost(t)
	relays := []peer.AddrInfo{{ID: relayHost.ID(), Addrs: relayHost.Addrs()}}

	start := time.Now()
	if err := waitDirect(ctx, caller, server.ID(), relays, nil); err != nil {
		t.Fatalf("waitDirect: %v", err)
	}
	if took := time.Since(start); took > knownDirectFirst {
		t.Fatalf("known direct reconnect took %v (want < %v)", took, knownDirectFirst)
	}
	time.Sleep(300 * time.Millisecond) // let any background rendezvous reach the relay
	if len(relayHost.Network().ConnsToPeer(caller.ID())) != 0 {
		t.Fatal("the relay was contacted (a budget-charged rendezvous) for a peer reachable directly")
	}
	for _, a := range caller.Peerstore().Addrs(server.ID()) {
		if strings.Contains(a.String(), "p2p-circuit") {
			t.Fatalf("a relay rendezvous was prepared for a peer reachable directly: %s", a)
		}
	}
}

// With no known address the existing rendezvous path is unchanged: circuit addresses are prepared.
func TestUnknownPeerStillUsesRendezvous(t *testing.T) {
	caller, server := newLoopbackHost(t), newLoopbackHost(t)
	relayHost := newLoopbackHost(t)
	relays := []peer.AddrInfo{{ID: relayHost.ID(), Addrs: relayHost.Addrs()}}
	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()
	_ = waitDirect(ctx, caller, server.ID(), relays, nil)
	found := false
	for _, a := range caller.Peerstore().Addrs(server.ID()) {
		if strings.Contains(a.String(), "p2p-circuit") {
			found = true
		}
	}
	if !found {
		t.Fatal("unknown peer: expected a rendezvous circuit to be prepared")
	}
}
