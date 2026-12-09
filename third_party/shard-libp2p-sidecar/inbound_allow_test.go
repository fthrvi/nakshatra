package main

import (
	"context"
	"io"
	"net"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/peer"
)

func newLoopbackHost(t *testing.T) host.Host {
	t.Helper()
	h, err := libp2p.New(libp2p.ListenAddrStrings("/ip4/127.0.0.1/tcp/0"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { h.Close() })
	return h
}

// One round trip through the inbound tunnel: true iff the engine's reply came back.
func tunnelRoundTrip(t *testing.T, caller, server host.Host) bool {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	if err := caller.Connect(ctx, peer.AddrInfo{ID: server.ID(), Addrs: server.Addrs()}); err != nil {
		t.Fatal(err)
	}
	s, err := caller.NewStream(ctx, server.ID(), activationProto)
	if err != nil {
		return false
	}
	defer s.Close()
	_ = s.SetDeadline(time.Now().Add(3 * time.Second))
	if _, err := s.Write([]byte("ping")); err != nil {
		return false
	}
	buf := make([]byte, 4)
	_, err = io.ReadFull(s, buf)
	return err == nil && string(buf) == "pong"
}

func TestInboundAllowFileGatesCallersByAuthenticatedPeerID(t *testing.T) {
	engine, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	go func() {
		for {
			c, err := engine.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) { defer c.Close(); b := make([]byte, 4); io.ReadFull(c, b); c.Write([]byte("pong")) }(c)
		}
	}()

	server, listed, stranger := newLoopbackHost(t), newLoopbackHost(t), newLoopbackHost(t)
	allow := filepath.Join(t.TempDir(), "inbound.allow")
	if err := os.WriteFile(allow, []byte("# callers\n"+listed.ID().String()+"\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	clock := time.Now()
	callers := &relayAllowlist{path: allow, now: func() time.Time { return clock }}
	runInboundGated(server, engine.Addr().String(), false, false, callers)

	if !tunnelRoundTrip(t, listed, server) {
		t.Fatal("listed caller was refused")
	}
	if tunnelRoundTrip(t, stranger, server) {
		t.Fatal("unlisted caller reached the engine")
	}
	// fail closed: an unreadable list admits nobody, not everybody
	if err := os.Remove(allow); err != nil {
		t.Fatal(err)
	}
	clock = clock.Add(time.Hour) // past the re-stat interval
	if tunnelRoundTrip(t, listed, server) {
		t.Fatal("missing allow file still admitted a caller")
	}
}

func TestInboundWithoutAllowFileKeepsLegacyBehaviour(t *testing.T) {
	engine, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	defer engine.Close()
	go func() {
		for {
			c, err := engine.Accept()
			if err != nil {
				return
			}
			go func(c net.Conn) { defer c.Close(); b := make([]byte, 4); io.ReadFull(c, b); c.Write([]byte("pong")) }(c)
		}
	}()
	server, caller := newLoopbackHost(t), newLoopbackHost(t)
	runInboundWithPolicy(server, engine.Addr().String(), false, false)
	if !tunnelRoundTrip(t, caller, server) {
		t.Fatal("ungated inbound refused a direct caller")
	}
}
