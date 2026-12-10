// Command sidecar is shard's libp2p transport daemon.
//
// One sidecar runs alongside the Python engine on every node. It owns the node's
// cryptographic identity (an ed25519 keypair -> libp2p PeerId) and carries the engine's
// inter-stage connections to/from its ring neighbours over authenticated, encrypted
// libp2p streams. It runs as a transparent TCP<->libp2p tunnel: the engine keeps its
// plain socket code and just talks to localhost; the sidecar does the network. This is
// what replaces the shared-SHARD_PSK TCP wire (phase0/wire.py).
//
// Per the boundary law (docs/INTEGRATION.md): pure engine plumbing. It knows nothing
// about $ZERO, accounts, payments, or the orchestrator — only peers and bytes.
//
// Modes:
//
//	-inbound HOST:PORT            tunnel: dial the local engine for each inbound stream
//	-nakd-inbound HOST:PORT       direct-only tunnel: dial nakd for each nakd stream
//	-dial-listen PATH             DIAL direct-only; activation FORWARD may opt into relay fallback
//	-forward LOCAL=PEER_MULTIADDR tunnel: listen LOCAL, carry each conn to PEER (repeatable)
//	-peer PEER_MULTIADDR          self-test: round-trip one frame to a listener (connectivity check)
//	(none)                        self-test listener: echo one frame back
package main

import (
	"bufio"
	"bytes"
	"container/list"
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/libp2p/go-libp2p"
	"github.com/libp2p/go-libp2p/core/connmgr"
	"github.com/libp2p/go-libp2p/core/control"
	"github.com/libp2p/go-libp2p/core/crypto"
	"github.com/libp2p/go-libp2p/core/host"
	"github.com/libp2p/go-libp2p/core/network"
	"github.com/libp2p/go-libp2p/core/peer"
	"github.com/libp2p/go-libp2p/core/peerstore"
	"github.com/libp2p/go-libp2p/core/protocol"
	rcmgr "github.com/libp2p/go-libp2p/p2p/host/resource-manager"
	relayclient "github.com/libp2p/go-libp2p/p2p/protocol/circuitv2/client"
	"github.com/multiformats/go-multiaddr"
	manet "github.com/multiformats/go-multiaddr/net"
	"golang.org/x/sys/unix"

	relayv2 "shard/sidecar/internal/identityrelay"
)

// activationProto is the stream protocol carrying inter-stage traffic (and the self-test).
const (
	activationProto       = "/shard/activation/1.0.0"
	nakdProto             = "/nakshatra/nakd/1.0.0"
	activationRelayReason = "shard activation stream"
	forceDirectReason     = "direct sidecar path"
	maxDialLine           = 512
	directDialRetries     = 3
	maxDirectDialAddrs    = 8
	maxConcurrentDials    = 16
	maxDynamicForwards    = 32
	// scripts/client.py's SIDECAR_FORWARD_CONTROL_TIMEOUT_S must remain longer
	// than this default: FORWARD waits for the direct path before replying.
	defaultDirectWait    = 15 * time.Second
	directDialRetryDelay = 250 * time.Millisecond
	directDialAttemptMax = 3 * time.Second
	// knownDirectFirst: when the peerstore already holds a safe direct address for the peer (it was
	// connected recently), dial THAT before opening a relay rendezvous circuit. Every circuit is
	// charged its full byte cap against the relay's per-peer daily budget, so a reconnect that could
	// have gone direct must not spend one. 2026-12-09: the hub exhausted its 2 GiB/day budget on
	// ~16 rendezvous circuits that carried a few KB each.
	knownDirectFirst  = 1500 * time.Millisecond
	forwardProtectTag = "nakshatra-forward"
	// relayReconnectDelay: pause after losing the relay before re-reserving (lets a restarting relay come up).
	relayReconnectDelay = 2 * time.Second

	defaultRelayCircuitBytes    = int64(64 << 20)
	defaultRelayCircuitDuration = 6 * time.Hour
	defaultRelayMaxCircuits     = 64
	defaultRelayCircuitsPerPeer = 2
	defaultRelayDailyBytes      = int64(20 << 30)
	defaultRelayPeerDailyBytes  = int64(2 << 30)
	defaultRelayConnsPerIP      = 32
	defaultRelayRateBurst       = 10.0
	defaultRelayRatePerSecond   = 1.0
	defaultRelayAllowStatEvery  = 250 * time.Millisecond
	defaultRelayAllowHashEvery  = 30 * time.Second
	maxRelayUsagePeers          = 10000
	maxRelayRateSources         = 10000
	maxRelayAllowFileBytes      = 1 << 20
	maxRelayAllowEntries        = 10000
)

// openActivationStream is the explicit relay-fallback primitive. Callers must reach it only after
// the operator opted into -relay-activation-fallback. go-libp2p marks relayed connections limited;
// without this context option Swarm.NewStream waits for a direct-path upgrade until the deadline.
func openActivationStream(
	ctx context.Context,
	p peer.ID,
	open func(context.Context, peer.ID, ...protocol.ID) (network.Stream, error),
) (network.Stream, error) {
	ctx = network.WithAllowLimitedConn(ctx, activationRelayReason)
	return open(ctx, p, activationProto)
}

// stringList is a repeatable string flag (used for -forward).
type stringList []string

func (s *stringList) String() string     { return strings.Join(*s, ",") }
func (s *stringList) Set(v string) error { *s = append(*s, v); return nil }

// loadOrCreateKey returns a stable node identity, persisting it to keyPath so a node
// keeps the same PeerId across restarts. This per-node key is what replaces the shared
// SHARD_PSK: a node proves who it is by holding this key, not by knowing a secret.
func loadOrCreateKey(keyPath string) (crypto.PrivKey, error) {
	if keyPath != "" {
		if b, err := os.ReadFile(keyPath); err == nil {
			return crypto.UnmarshalPrivateKey(b)
		}
	}
	priv, _, err := crypto.GenerateEd25519Key(rand.Reader)
	if err != nil {
		return nil, err
	}
	if keyPath != "" {
		b, err := crypto.MarshalPrivateKey(priv)
		if err != nil {
			return nil, err
		}
		if err := os.WriteFile(keyPath, b, 0o600); err != nil {
			return nil, err
		}
	}
	return priv, nil
}

// writeFrame / readFrame: a 4-byte big-endian length prefix + payload (the self-test wire).
func writeFrame(w io.Writer, b []byte) error {
	var hdr [4]byte
	binary.BigEndian.PutUint32(hdr[:], uint32(len(b)))
	if _, err := w.Write(hdr[:]); err != nil {
		return err
	}
	_, err := w.Write(b)
	return err
}

func readFrame(r io.Reader) ([]byte, error) {
	var hdr [4]byte
	if _, err := io.ReadFull(r, hdr[:]); err != nil {
		return nil, err
	}
	b := make([]byte, binary.BigEndian.Uint32(hdr[:]))
	_, err := io.ReadFull(r, b)
	return b, err
}

type natOpts struct {
	quic                bool
	relayService        bool
	disableHolePunching bool
	announce            string
	staticRelays        []peer.AddrInfo
	dialPolicy          *outboundDialPolicy
	relayConfig         *relayServerConfig
	// ipv6Listen is a test seam for hosts where binding IPv6 fails. Production uses
	// h.Network().Listen. IPv6 is deliberately added after the IPv4 host starts so a
	// kernel or container without IPv6 cannot take the sidecar down.
	ipv6Listen func(multiaddr.Multiaddr) error
}

// relayServerConfig keeps the public rendezvous useful for inference while bounding every
// resource dimension the circuit-v2 API exposes. The API reports transferred bytes without a
// peer id, so byte budgets are enforced conservatively on established circuits: each successful
// circuit is charged its full possible traffic in both directions.
type relayServerConfig struct {
	circuitBytes    int64
	circuitDuration time.Duration
	maxCircuits     int
	circuitsPerPeer int
	dailyBytes      int64
	peerDailyBytes  int64
	allowFile       string
	statePath       string
	// connsPerIP: connections the relay host accepts from one public IPv4 address (IPv6: per /56,
	// 8x per /48). go-libp2p's default is 8, which one household (several machines, several
	// sidecars each) or a campus NAT exceeds; the relay then refuses the connection before any
	// identity check (observed 2026-12-09). Admission is still per identity (allow file, budgets).
	connsPerIP int
}

func defaultRelayServerConfig() relayServerConfig {
	return relayServerConfig{
		connsPerIP:   defaultRelayConnsPerIP,
		circuitBytes: defaultRelayCircuitBytes, circuitDuration: defaultRelayCircuitDuration,
		maxCircuits: defaultRelayMaxCircuits, circuitsPerPeer: defaultRelayCircuitsPerPeer,
		dailyBytes: defaultRelayDailyBytes, peerDailyBytes: defaultRelayPeerDailyBytes,
	}
}

func (c relayServerConfig) resources() (relayv2.Resources, *relayGuard, error) {
	if c.circuitBytes <= 0 || c.circuitDuration <= 0 || c.maxCircuits <= 0 ||
		c.circuitsPerPeer <= 0 || c.dailyBytes <= 0 || c.peerDailyBytes <= 0 {
		return relayv2.Resources{}, nil, fmt.Errorf("relay limits must all be positive")
	}
	if c.circuitsPerPeer > c.maxCircuits {
		return relayv2.Resources{}, nil, fmt.Errorf("relay-circuits-per-peer cannot exceed relay-max-circuits")
	}
	if c.circuitBytes > (1<<63-1)/2 {
		return relayv2.Resources{}, nil, fmt.Errorf("relay-circuit-bytes is too large")
	}
	charge := c.circuitBytes * 2
	if c.peerDailyBytes < charge || c.dailyBytes < charge {
		return relayv2.Resources{}, nil, fmt.Errorf("relay daily byte budgets must cover one bidirectional circuit")
	}
	r := relayv2.DefaultResources()
	r.Limit = &relayv2.RelayLimit{Duration: c.circuitDuration, Data: c.circuitBytes}
	r.MaxCircuits = c.circuitsPerPeer
	guard, err := newRelayGuard(c)
	if err != nil {
		return relayv2.Resources{}, nil, err
	}
	return r, guard, nil
}

type relayPeerUsage struct {
	Bytes    int64 `json:"bytes"`
	LastSeen int64 `json:"last_seen"`
}

type relayDayUsage struct {
	GlobalBytes int64                     `json:"global_bytes"`
	Peers       map[string]relayPeerUsage `json:"peers"`
}

type relayBudgetState struct {
	MaxDay string                    `json:"max_day"`
	Days   map[string]*relayDayUsage `json:"days"`
}

type relayAttempt struct {
	src, dest peer.ID
	active    bool
	// day the full cap was charged to (set at ConnectEstablished); the close-time refund goes there.
	chargedDay string
}

// relayCircuitFloorBytes is the least an established circuit costs after its close-time refund, so
// open/close churn within the rate limit still spends budget. A rendezvous (DCUtR hole punch) relays a
// few KB; before 2026-12-09 it was charged the full 2×64 MiB cap and ~16 of them exhausted a peer's
// 2 GiB/day.
const relayCircuitFloorBytes = int64(1 << 20)

type relayTokenBucket struct {
	tokens   float64
	last     time.Time
	lastSeen time.Time
	lru      *list.Element
}

type relayAllowSignature struct {
	dev, ino uint64
	size     int64
	mtimeNS  int64
	hash     [sha256.Size]byte
}

func (s relayAllowSignature) sameMetadata(other relayAllowSignature) bool {
	return s.dev == other.dev && s.ino == other.ino && s.size == other.size && s.mtimeNS == other.mtimeNS
}

// relayAllowlist opens the operator-owned file with O_NOFOLLOW on a bounded cadence, validates
// metadata, and only rereads that same descriptor on metadata change or the slower hash cadence.
// An explicitly configured file is fail-closed: missing, unreadable, oversized, or malformed
// denies everyone.
type relayAllowlist struct {
	path       string
	mu         sync.Mutex
	signature  relayAllowSignature
	loaded     bool
	allowed    map[peer.ID]struct{}
	lastErrKey string
	lastStat   time.Time
	lastHash   time.Time
	statEvery  time.Duration
	hashEvery  time.Duration
	now        func() time.Time
}

func relayAllowEntry(line string) (peer.ID, error) {
	if len(line) == 64 {
		raw, err := hex.DecodeString(line)
		if err == nil {
			pub, err := crypto.UnmarshalEd25519PublicKey(raw)
			if err != nil {
				return "", err
			}
			return peer.IDFromPublicKey(pub)
		}
	}
	return peer.Decode(line)
}

func (a *relayAllowlist) contains(p peer.ID) bool {
	return a.containsAll(p)
}

func (a *relayAllowlist) containsAll(peers ...peer.ID) bool {
	if a == nil || a.path == "" {
		return true
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	now := time.Now()
	if a.now != nil {
		now = a.now()
	}
	statEvery := a.statEvery
	if statEvery <= 0 {
		statEvery = defaultRelayAllowStatEvery
	}
	hashEvery := a.hashEvery
	if hashEvery <= 0 {
		hashEvery = defaultRelayAllowHashEvery
	}
	if !a.lastStat.IsZero() && !now.Before(a.lastStat) && now.Sub(a.lastStat) < statEvery {
		return a.containsCachedLocked(peers)
	}
	a.lastStat = now
	fd, err := unix.Open(a.path, unix.O_RDONLY|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0)
	if err != nil {
		a.failLocked(fmt.Sprintf("open: %v", err))
		return false
	}
	f := os.NewFile(uintptr(fd), a.path)
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		a.failLocked(fmt.Sprintf("fstat: %v", err))
		return false
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		a.failLocked("fstat returned unsupported metadata")
		return false
	}
	if !info.Mode().IsRegular() {
		a.failLocked("not a regular file")
		return false
	}
	if info.Size() > maxRelayAllowFileBytes {
		a.failLocked(fmt.Sprintf("file is %d bytes; limit is %d", info.Size(), maxRelayAllowFileBytes))
		return false
	}
	metadata := relayAllowSignature{dev: uint64(stat.Dev), ino: stat.Ino, size: info.Size(), mtimeNS: stat.Mtim.Nano()}
	if a.loaded && metadata.sameMetadata(a.signature) && !a.lastHash.IsZero() &&
		!now.Before(a.lastHash) && now.Sub(a.lastHash) < hashEvery {
		return a.containsCachedLocked(peers)
	}
	body, err := io.ReadAll(io.LimitReader(f, maxRelayAllowFileBytes+1))
	if err != nil {
		a.failLocked(fmt.Sprintf("read: %v", err))
		return false
	}
	if len(body) > maxRelayAllowFileBytes {
		a.failLocked(fmt.Sprintf("file exceeds %d-byte limit", maxRelayAllowFileBytes))
		return false
	}
	sig := metadata
	sig.hash = sha256.Sum256(body)
	a.lastHash = now
	if !a.loaded || sig != a.signature {
		allowed := make(map[peer.ID]struct{})
		scanner := bufio.NewScanner(bytes.NewReader(body))
		scanner.Buffer(make([]byte, 4096), maxRelayAllowFileBytes)
		entries := 0
		lineNo := 0
		for scanner.Scan() {
			lineNo++
			line := strings.TrimSpace(scanner.Text())
			if line == "" || strings.HasPrefix(line, "#") {
				continue
			}
			entries++
			if entries > maxRelayAllowEntries {
				a.failLocked(fmt.Sprintf("line %d: more than %d entries", lineNo, maxRelayAllowEntries))
				return false
			}
			pid, err := relayAllowEntry(line)
			if err != nil {
				a.failLocked(fmt.Sprintf("line %d: %v", lineNo, err))
				return false
			}
			allowed[pid] = struct{}{}
		}
		if err := scanner.Err(); err != nil {
			a.failLocked(fmt.Sprintf("line %d: scan: %v", lineNo+1, err))
			return false
		}
		a.allowed, a.signature, a.loaded, a.lastErrKey = allowed, sig, true, ""
		log.Printf("relay allow file %s loaded: %d identities", a.path, len(allowed))
	}
	return a.containsCachedLocked(peers)
}

func (a *relayAllowlist) containsCachedLocked(peers []peer.ID) bool {
	if !a.loaded {
		return false
	}
	for _, p := range peers {
		if _, ok := a.allowed[p]; !ok {
			return false
		}
	}
	return true
}

func (a *relayAllowlist) failLocked(reason string) {
	a.allowed = nil
	a.loaded = false
	key := a.path + ": " + reason
	if key != a.lastErrKey {
		log.Printf("relay allow file %s unusable; denying all peers: %s", a.path, reason)
		a.lastErrKey = key
	}
}

// relayGuard is the relay's identity-bearing admission controller. AdmitConnect returns a stable
// token; the relay service returns that exact token on establish, failure, and close. Pending and
// active circuits therefore share exact global/per-peer concurrency and budget reservations.
type relayGuard struct {
	mu              sync.Mutex
	maxCircuits     int
	circuitsPerPeer int
	circuitCharge   int64
	dailyBytes      int64
	peerDailyBytes  int64
	active          int
	attempts        map[uint64]*relayAttempt
	nextAttempt     uint64
	allowlist       *relayAllowlist
	statePath       string
	stateLock       *os.File
	state           relayBudgetState
	stateBroken     bool
	rateMu          sync.Mutex
	rate            map[string]*relayTokenBucket
	rateLRU         *list.List
	now             func() time.Time
}

func newRelayGuard(c relayServerConfig) (*relayGuard, error) {
	g := &relayGuard{
		maxCircuits: c.maxCircuits, circuitsPerPeer: c.circuitsPerPeer,
		circuitCharge: c.circuitBytes * 2,
		dailyBytes:    c.dailyBytes, peerDailyBytes: c.peerDailyBytes,
		allowlist: &relayAllowlist{path: c.allowFile}, statePath: c.statePath,
		state:    relayBudgetState{Days: make(map[string]*relayDayUsage)},
		attempts: make(map[uint64]*relayAttempt),
		rate:     make(map[string]*relayTokenBucket), rateLRU: list.New(), now: time.Now,
	}
	if err := g.loadState(); err != nil {
		g.Close()
		return nil, fmt.Errorf("relay state: %w", err)
	}
	if c.allowFile != "" {
		_ = g.allowlist.containsAll() // eager load/log; an unusable file remains fail-closed
	}
	return g, nil
}

func validateRelayStateFile(info os.FileInfo, path string) error {
	if !info.Mode().IsRegular() {
		return fmt.Errorf("%s is not a regular file", path)
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok {
		return fmt.Errorf("%s has unsupported ownership metadata", path)
	}
	if stat.Uid != uint32(os.Geteuid()) {
		return fmt.Errorf("%s is owned by uid %d, want running uid %d", path, stat.Uid, os.Geteuid())
	}
	if info.Mode().Perm()&0o022 != 0 {
		return fmt.Errorf("%s is group/world writable (mode %04o)", path, info.Mode().Perm())
	}
	return nil
}

func (g *relayGuard) loadState() error {
	if g.statePath == "" {
		return nil
	}
	dir := filepath.Dir(g.statePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	lockPath := g.statePath + ".lock"
	lockFD, err := unix.Open(lockPath, unix.O_RDWR|unix.O_CREAT|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0o600)
	if err != nil {
		return fmt.Errorf("open lock %s: %w", lockPath, err)
	}
	lock := os.NewFile(uintptr(lockFD), lockPath)
	lockInfo, err := lock.Stat()
	if err != nil {
		lock.Close()
		return fmt.Errorf("fstat lock %s: %w", lockPath, err)
	}
	if err := validateRelayStateFile(lockInfo, lockPath); err != nil {
		lock.Close()
		return err
	}
	if err := unix.Flock(lockFD, unix.LOCK_EX|unix.LOCK_NB); err != nil {
		lock.Close()
		return fmt.Errorf("state is already locked by another relay: %s", g.statePath)
	}
	g.stateLock = lock

	fd, err := unix.Open(g.statePath, unix.O_RDONLY|unix.O_CLOEXEC|unix.O_NOFOLLOW, 0)
	if errors.Is(err, unix.ENOENT) {
		return nil
	}
	if err != nil {
		return fmt.Errorf("open %s: %w", g.statePath, err)
	}
	f := os.NewFile(uintptr(fd), g.statePath)
	defer f.Close()
	info, err := f.Stat()
	if err != nil {
		return fmt.Errorf("fstat %s: %w", g.statePath, err)
	}
	if err := validateRelayStateFile(info, g.statePath); err != nil {
		return err
	}
	body, err := io.ReadAll(f)
	if err != nil {
		return fmt.Errorf("read %s: %w", g.statePath, err)
	}
	var state relayBudgetState
	if err := json.Unmarshal(body, &state); err != nil {
		return err
	}
	if state.Days == nil {
		state.Days = make(map[string]*relayDayUsage)
	}
	if state.MaxDay != "" {
		if _, err := time.Parse("2006-01-02", state.MaxDay); err != nil {
			return fmt.Errorf("invalid max_day: %w", err)
		}
	}
	for day, usage := range state.Days {
		if _, err := time.Parse("2006-01-02", day); err != nil || usage == nil || usage.GlobalBytes < 0 {
			return fmt.Errorf("invalid usage day %q", day)
		}
		if usage.Peers == nil {
			usage.Peers = make(map[string]relayPeerUsage)
		}
		for id, p := range usage.Peers {
			if _, err := peer.Decode(id); err != nil || p.Bytes < 0 {
				return fmt.Errorf("invalid peer usage for %q", id)
			}
		}
	}
	g.state = state
	g.pruneUsageLocked()
	return nil
}

func (g *relayGuard) persistStateLocked() error {
	if g.statePath == "" {
		return nil
	}
	dir := filepath.Dir(g.statePath)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return err
	}
	body, err := json.MarshalIndent(g.state, "", "  ")
	if err != nil {
		return err
	}
	tmp, err := os.CreateTemp(dir, ".relay-state-*")
	if err != nil {
		return err
	}
	tmpName := tmp.Name()
	ok := false
	defer func() {
		if !ok {
			_ = os.Remove(tmpName)
		}
	}()
	if err := tmp.Chmod(0o600); err != nil {
		_ = tmp.Close()
		return err
	}
	if _, err := tmp.Write(body); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Sync(); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	if err := os.Rename(tmpName, g.statePath); err != nil {
		return err
	}
	dirFile, err := os.Open(dir)
	if err != nil {
		return err
	}
	if err := dirFile.Sync(); err != nil {
		dirFile.Close()
		return err
	}
	if err := dirFile.Close(); err != nil {
		return err
	}
	ok = true
	return nil
}

func (g *relayGuard) Close() error {
	if g == nil || g.stateLock == nil {
		return nil
	}
	err := g.stateLock.Close()
	g.stateLock = nil
	return err
}

func (g *relayGuard) effectiveDayLocked() (string, bool) {
	day := g.now().UTC().Format("2006-01-02")
	changed := false
	advanced := false
	if g.state.MaxDay == "" || day > g.state.MaxDay {
		g.state.MaxDay = day
		changed = true
		advanced = true
	} else if day < g.state.MaxDay {
		day = g.state.MaxDay
	}
	if g.state.Days[day] == nil {
		g.state.Days[day] = &relayDayUsage{Peers: make(map[string]relayPeerUsage)}
		changed = true
	}
	if advanced {
		usage := g.state.Days[day]
		for _, attempt := range g.attempts {
			if attempt.active {
				g.chargeAttemptLocked(usage, attempt)
			}
		}
	}
	if g.pruneUsageLocked() {
		changed = true
	}
	return day, changed
}

func (g *relayGuard) chargeAttemptLocked(usage *relayDayUsage, attempt *relayAttempt) {
	usage.GlobalBytes += g.circuitCharge
	for _, p := range []peer.ID{attempt.src, attempt.dest} {
		key := p.String()
		entry := usage.Peers[key]
		entry.Bytes += g.circuitCharge
		entry.LastSeen = g.now().Unix()
		usage.Peers[key] = entry
		if attempt.dest == attempt.src {
			break
		}
	}
}

func (g *relayGuard) pruneUsageLocked() bool {
	if g.state.Days == nil {
		g.state.Days = make(map[string]*relayDayUsage)
		return true
	}
	maxDay, err := time.Parse("2006-01-02", g.state.MaxDay)
	if err != nil {
		return false
	}
	cutoff := maxDay.AddDate(0, 0, -2).Format("2006-01-02")
	changed := false
	for day := range g.state.Days {
		if day < cutoff {
			delete(g.state.Days, day)
			changed = true
		}
	}
	return changed
}

func (g *relayGuard) usagePeerCountLocked() int {
	total := 0
	for _, day := range g.state.Days {
		total += len(day.Peers)
	}
	return total
}

func relaySourceIP(addr multiaddr.Multiaddr) string {
	if ip, err := addr.ValueForProtocol(multiaddr.P_IP4); err == nil {
		return ip
	}
	if ip, err := addr.ValueForProtocol(multiaddr.P_IP6); err == nil {
		return ip
	}
	return addr.String()
}

func relayRateSource(src peer.ID, addr multiaddr.Multiaddr) string {
	return src.String() + "\x00" + relaySourceIP(addr)
}

func (g *relayGuard) allowRate(src peer.ID, addr multiaddr.Multiaddr) bool {
	g.rateMu.Lock()
	defer g.rateMu.Unlock()
	source := relayRateSource(src, addr)
	now := g.now()
	b := g.rate[source]
	if b != nil && now.Sub(b.lastSeen) > 48*time.Hour {
		g.rateLRU.Remove(b.lru)
		delete(g.rate, source)
		b = nil
	}
	if b == nil {
		if len(g.rate) >= maxRelayRateSources {
			oldest := g.rateLRU.Back()
			if oldest != nil {
				delete(g.rate, oldest.Value.(string))
				g.rateLRU.Remove(oldest)
			}
		}
		b = &relayTokenBucket{tokens: defaultRelayRateBurst, last: now}
		b.lru = g.rateLRU.PushFront(source)
		g.rate[source] = b
	} else {
		g.rateLRU.MoveToFront(b.lru)
	}
	elapsed := now.Sub(b.last).Seconds()
	if elapsed > 0 {
		b.tokens += elapsed * defaultRelayRatePerSecond
		if b.tokens > defaultRelayRateBurst {
			b.tokens = defaultRelayRateBurst
		}
	}
	b.last, b.lastSeen = now, now
	if b.tokens < 1 {
		return false
	}
	b.tokens--
	return true
}

func (g *relayGuard) AllowReserve(p peer.ID, _ multiaddr.Multiaddr) bool {
	return g.allowlist.contains(p)
}

func (g *relayGuard) AdmitConnect(src peer.ID, addr multiaddr.Multiaddr, dest peer.ID) (uint64, bool) {
	// Authentication has already bound src to the libp2p connection. Rate-limit that identity/IP
	// pair before any allow-file stat/read/hash work; the LRU is independent of the budget mutex.
	if !g.allowRate(src, addr) {
		return 0, false
	}
	if !g.allowlist.containsAll(src, dest) {
		return 0, false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	if g.stateBroken || len(g.attempts) >= g.maxCircuits {
		return 0, false
	}
	day, changed := g.effectiveDayLocked()
	if changed {
		if err := g.persistStateLocked(); err != nil {
			g.stateBroken = true
			log.Printf("relay state persist failed; denying new circuits: %v", err)
			return 0, false
		}
	}
	usage := g.state.Days[day]
	pendingGlobal := int64(0)
	peerCircuits := map[peer.ID]int{}
	reservedNewPeers := map[string]struct{}{}
	for _, attempt := range g.attempts {
		peerCircuits[attempt.src]++
		if attempt.dest != attempt.src {
			peerCircuits[attempt.dest]++
		}
		if !attempt.active {
			pendingGlobal += g.circuitCharge
			for _, p := range []peer.ID{attempt.src, attempt.dest} {
				if _, exists := usage.Peers[p.String()]; !exists {
					reservedNewPeers[p.String()] = struct{}{}
				}
				if attempt.src == attempt.dest {
					break
				}
			}
		}
	}
	if pendingGlobal > g.dailyBytes-g.circuitCharge ||
		usage.GlobalBytes > g.dailyBytes-g.circuitCharge-pendingGlobal {
		return 0, false
	}
	peers := []peer.ID{src}
	if dest != src {
		peers = append(peers, dest)
	}
	for _, p := range peers {
		if peerCircuits[p] >= g.circuitsPerPeer {
			return 0, false
		}
		entry, exists := usage.Peers[p.String()]
		pendingPeer := int64(0)
		for _, attempt := range g.attempts {
			if !attempt.active && (attempt.src == p || attempt.dest == p) {
				pendingPeer += g.circuitCharge
			}
		}
		if pendingPeer > g.peerDailyBytes-g.circuitCharge ||
			entry.Bytes > g.peerDailyBytes-g.circuitCharge-pendingPeer {
			return 0, false
		}
		if !exists {
			reservedNewPeers[p.String()] = struct{}{}
			if g.usagePeerCountLocked()+len(reservedNewPeers) > maxRelayUsagePeers {
				return 0, false
			}
		}
	}
	g.nextAttempt++
	g.attempts[g.nextAttempt] = &relayAttempt{src: src, dest: dest}
	return g.nextAttempt, true
}

func (g *relayGuard) ConnectFailed(token uint64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if attempt := g.attempts[token]; attempt != nil && !attempt.active {
		delete(g.attempts, token)
	}
}

func (g *relayGuard) ConnectEstablished(token uint64) {
	g.mu.Lock()
	defer g.mu.Unlock()
	attempt := g.attempts[token]
	if attempt == nil || attempt.active {
		return
	}
	day, _ := g.effectiveDayLocked()
	attempt.active = true
	attempt.chargedDay = day
	g.active++
	usage := g.state.Days[day]
	g.chargeAttemptLocked(usage, attempt)
	if err := g.persistStateLocked(); err != nil {
		g.stateBroken = true
		log.Printf("relay state persist failed after established circuit; denying new circuits: %v", err)
	}
}

// ConnectClosedWithBytes settles an established circuit at what it actually relayed (both directions,
// at least relayCircuitFloorBytes): the full cap charged at establishment is the conservative hold
// while the circuit is open — concurrent circuits can never exceed the budget — and the unused part is
// refunded to the day it was charged to. A relay that dies mid-circuit keeps the full charge.
func (g *relayGuard) ConnectClosedWithBytes(token uint64, d time.Duration, relayedBytes int64) {
	g.mu.Lock()
	attempt := g.attempts[token]
	if attempt != nil && attempt.active {
		relayedBytes = max(0, relayedBytes)
		// The floor is charged to the global budget and to the peer that OPENED the circuit only. The
		// destination pays for what was actually relayed: otherwise any admitted peer could drain
		// another's daily budget 1 MiB per empty circuit without that peer doing anything.
		// Both costs are capped at what was charged, so the destination is refunded even when the
		// floor is larger than a (small, configured) circuit cap.
		srcCost := min(max(relayedBytes, relayCircuitFloorBytes), g.circuitCharge)
		refunds := map[peer.ID]int64{attempt.src: g.circuitCharge - srcCost}
		if attempt.dest != attempt.src {
			refunds[attempt.dest] = g.circuitCharge - min(relayedBytes, g.circuitCharge)
		}
		changed := false
		if usage := g.state.Days[attempt.chargedDay]; usage != nil {
			if refund := g.circuitCharge - srcCost; refund > 0 {
				usage.GlobalBytes = max(0, usage.GlobalBytes-refund)
				changed = true
			}
			for p, refund := range refunds {
				key := p.String()
				if entry, ok := usage.Peers[key]; ok && refund > 0 {
					entry.Bytes = max(0, entry.Bytes-refund)
					usage.Peers[key] = entry
					changed = true
				}
			}
		}
		if changed {
			if err := g.persistStateLocked(); err != nil {
				g.stateBroken = true
				log.Printf("relay state persist failed after circuit refund; denying new circuits: %v", err)
			}
		}
	}
	g.mu.Unlock()
	g.ConnectClosed(token, d)
}

func (g *relayGuard) ConnectClosed(token uint64, _ time.Duration) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if attempt := g.attempts[token]; attempt != nil && attempt.active {
		// Observe a UTC rollover before removing the circuit, or a circuit that crosses midnight
		// and closes before the next admission would escape the new day's conservative charge.
		_, changed := g.effectiveDayLocked()
		if changed {
			if err := g.persistStateLocked(); err != nil {
				g.stateBroken = true
				log.Printf("relay state persist failed after day rollover; denying new circuits: %v", err)
			}
		}
		delete(g.attempts, token)
		g.active--
	}
}

// outboundDialPolicy is the host-wide SSRF boundary for peer-supplied addresses.
// Identify and Identify Push can replace peerstore entries at any time, so filtering
// the peerstore is only hygiene; the connection gater is the enforcement point.
// Peers named by an operator flag are exempt so explicitly configured loopback test,
// forward, and relay endpoints continue to work exactly as supplied.
type outboundDialPolicy struct {
	explicitPeers       map[peer.ID]struct{}
	explicitRelayRoutes []string
	dialMu              sync.RWMutex
	dialCandidates      map[peer.ID]map[string]struct{}
	dialLocks           [32]sync.Mutex
}

var _ connmgr.ConnectionGater = (*outboundDialPolicy)(nil)

func newOutboundDialPolicy(relays []peer.AddrInfo, forwards []string, selfTestPeer string) (*outboundDialPolicy, error) {
	p := &outboundDialPolicy{
		explicitPeers:  make(map[peer.ID]struct{}),
		dialCandidates: make(map[peer.ID]map[string]struct{}),
	}
	for _, relay := range relays {
		p.explicitPeers[relay.ID] = struct{}{}
		for _, addr := range relay.Addrs {
			route := addr.Encapsulate(multiaddr.StringCast("/p2p/" + relay.ID.String()))
			route = route.Encapsulate(multiaddr.StringCast("/p2p-circuit"))
			p.explicitRelayRoutes = append(p.explicitRelayRoutes, route.String())
		}
	}
	for _, forward := range forwards {
		parts := strings.SplitN(forward, "=", 2)
		if len(parts) != 2 {
			return nil, fmt.Errorf("bad -forward %q (want localAddr=peerMultiaddr)", forward)
		}
		if err := p.addExplicitPeer(parts[1]); err != nil {
			return nil, fmt.Errorf("bad -forward %q: %w", forward, err)
		}
	}
	if selfTestPeer != "" {
		if err := p.addExplicitPeer(selfTestPeer); err != nil {
			return nil, fmt.Errorf("bad -peer: %w", err)
		}
	}
	return p, nil
}

func (p *outboundDialPolicy) addExplicitPeer(value string) error {
	addr, err := multiaddr.NewMultiaddr(value)
	if err != nil {
		return err
	}
	info, err := peer.AddrInfoFromP2pAddr(addr)
	if err != nil {
		return err
	}
	p.explicitPeers[info.ID] = struct{}{}
	return nil
}

func (p *outboundDialPolicy) InterceptPeerDial(id peer.ID) bool {
	// Peer identity alone has no network location to classify. Every actual outbound
	// address is checked below after libp2p has resolved it.
	return id != ""
}

func (p *outboundDialPolicy) InterceptAddrDial(id peer.ID, addr multiaddr.Multiaddr) bool {
	value := addr.String()
	p.dialMu.RLock()
	candidates, bounded := p.dialCandidates[id]
	_, selected := candidates[value]
	p.dialMu.RUnlock()
	if bounded {
		// Entries are installed only from the safe direct selector or from routes
		// derived from operator-configured relays.
		return selected
	}
	for _, route := range p.explicitRelayRoutes {
		if value == route || strings.HasPrefix(value, route+"/") {
			return true
		}
	}
	if _, ok := p.explicitPeers[id]; ok {
		return true
	}
	ip, err := manet.ToIP(addr)
	if err != nil {
		return false
	}
	if testAllowLoopbackDirectDials && ip.IsLoopback() {
		return true
	}
	if !safeOutboundIP(ip) {
		return false
	}
	return true
}

// withDialCandidates constrains the swarm itself, which otherwise re-reads every
// peerstore address even when Host.Connect receives a shorter AddrInfo. Dials to the
// same peer are serialized while the gater exposes exactly this attempt's candidates.
func (p *outboundDialPolicy) withDialCandidates(id peer.ID, addrs []multiaddr.Multiaddr, dial func() error) error {
	var shard byte
	for _, b := range []byte(id) {
		shard ^= b
	}
	lock := &p.dialLocks[int(shard)%len(p.dialLocks)]
	lock.Lock()
	defer lock.Unlock()

	selected := make(map[string]struct{}, len(addrs))
	for _, addr := range addrs {
		selected[addr.String()] = struct{}{}
	}
	p.dialMu.Lock()
	p.dialCandidates[id] = selected
	p.dialMu.Unlock()
	defer func() {
		p.dialMu.Lock()
		delete(p.dialCandidates, id)
		p.dialMu.Unlock()
	}()
	return dial()
}

func safeOutboundIP(ip net.IP) bool {
	return ip.IsGlobalUnicast() && !ip.IsLoopback() && !ip.IsUnspecified() &&
		!ip.IsLinkLocalUnicast() && !ip.IsLinkLocalMulticast() && !ip.IsMulticast()
}

func (p *outboundDialPolicy) InterceptAccept(network.ConnMultiaddrs) bool { return true }

func (p *outboundDialPolicy) InterceptSecured(network.Direction, peer.ID, network.ConnMultiaddrs) bool {
	return true
}

func (p *outboundDialPolicy) InterceptUpgraded(network.Conn) (bool, control.DisconnectReason) {
	return true, 0
}

// tcpToQuic derives a QUIC listen addr from a TCP one: /ip4/x/tcp/P -> /ip4/x/udp/P/quic-v1.
func tcpToQuic(maddr string) string {
	i := strings.Index(maddr, "/tcp/")
	if i < 0 {
		return ""
	}
	port := maddr[i+len("/tcp/"):]
	if j := strings.Index(port, "/"); j >= 0 {
		port = port[:j]
	}
	return maddr[:i] + "/udp/" + port + "/quic-v1"
}

// wildcardIPv6ListenAddrs mirrors an IPv4 wildcard TCP listener onto IPv6. A fixed
// port stays fixed; port zero deliberately remains zero so the kernel can choose it.
func wildcardIPv6ListenAddrs(listen string, quic bool) []multiaddr.Multiaddr {
	addr, err := multiaddr.NewMultiaddr(listen)
	if err != nil {
		return nil
	}
	ip4, err := addr.ValueForProtocol(multiaddr.P_IP4)
	if err != nil || ip4 != "0.0.0.0" {
		return nil
	}
	port, err := addr.ValueForProtocol(multiaddr.P_TCP)
	if err != nil {
		return nil
	}
	strings := []string{"/ip6/::/tcp/" + port}
	if quic {
		strings = append(strings, "/ip6/::/udp/"+port+"/quic-v1")
	}
	out := make([]multiaddr.Multiaddr, 0, len(strings))
	for _, s := range strings {
		out = append(out, multiaddr.StringCast(s))
	}
	return out
}

type relayHost struct {
	host.Host
	relay *relayv2.Relay
	guard *relayGuard
}

func (h *relayHost) Close() error {
	return errors.Join(h.relay.Close(), h.guard.Close(), h.Host.Close())
}

func newHost(priv crypto.PrivKey, listen string, n natOpts) (host.Host, error) {
	// libp2p defaults give Noise/TLS encryption + a stream muxer; every link is
	// authenticated to the peer's key. The NAT stack (DCUtR hole-punching + circuit
	// relay) lets home GPUs behind NAT join; QUIC (udp) hole-punches more reliably.
	listens := []string{listen}
	if n.quic {
		if q := tcpToQuic(listen); q != "" {
			listens = append(listens, q)
		}
	}
	opts := []libp2p.Option{
		libp2p.Identity(priv),
		libp2p.ListenAddrStrings(listens...),
	}
	dialPolicy := n.dialPolicy
	if dialPolicy == nil {
		dialPolicy, _ = newOutboundDialPolicy(n.staticRelays, nil, "")
	}
	opts = append(opts, libp2p.ConnectionGater(dialPolicy))
	if !n.disableHolePunching {
		opts = append(opts, libp2p.EnableHolePunching()) // DCUtR: punch a direct hole between two NAT'd peers
	}
	if n.announce != "" {
		// libp2p only sees container-internal addrs behind Vast's port mapping; advertise
		// the real public addr so reservations/circuit addrs others get are actually dialable.
		ann, err := multiaddr.NewMultiaddr(n.announce)
		if err != nil {
			return nil, err
		}
		opts = append(opts, libp2p.AddrsFactory(func(addrs []multiaddr.Multiaddr) []multiaddr.Multiaddr {
			return append([]multiaddr.Multiaddr{ann}, addrs...)
		}))
	}
	var relayResources relayv2.Resources
	var relayGuard *relayGuard
	if n.relayService {
		// be a public relay (circuit-relay-v2) + an AutoNAT server (so NAT'd peers can
		// learn their reachability + observed address from us). Force public reachability
		// so the hop service activates immediately.
		cfg := defaultRelayServerConfig()
		if n.relayConfig != nil {
			cfg = *n.relayConfig
		}
		resources, guard, err := cfg.resources()
		if err != nil {
			return nil, err
		}
		relayResources, relayGuard = resources, guard
		rm, err := relayResourceManager(cfg.connsPerIP)
		if err != nil {
			guard.Close()
			return nil, err
		}
		opts = append(opts, libp2p.ResourceManager(rm))
		opts = append(opts,
			libp2p.ForceReachabilityPublic(), libp2p.EnableNATService(),
		)
	}
	// NAT'd nodes reserve on relays explicitly (in main) and let AutoNAT + the
	// observed-address manager (from several observer peers) determine reachability — so
	// DCUtR can hole-punch when the NAT is cone-type. Forcing private here is wrong: it
	// leaves holepunch with no public address to offer ("waiting for a public address").
	h, err := libp2p.New(opts...)
	if err != nil {
		if relayGuard != nil {
			relayGuard.Close()
		}
		return nil, err
	}
	var wrapped host.Host = h
	if relayGuard != nil {
		relayService, err := relayv2.New(h,
			relayv2.WithResources(relayResources),
			relayv2.WithAdmission(relayGuard),
		)
		if err != nil {
			h.Close()
			relayGuard.Close()
			return nil, err
		}
		wrapped = &relayHost{Host: h, relay: relayService, guard: relayGuard}
	}
	listenIPv6 := n.ipv6Listen
	if listenIPv6 == nil {
		listenIPv6 = func(addr multiaddr.Multiaddr) error {
			return h.Network().Listen(addr)
		}
	}
	for _, addr := range wildcardIPv6ListenAddrs(listen, n.quic) {
		if err := listenIPv6(addr); err != nil {
			log.Printf("IPv6 listen %s: %v (continuing)", addr, err)
		}
	}
	return wrapped, nil
}

// fullAddrs returns this host's dialable /p2p multiaddrs (addr + /p2p/<peerid>).
func fullAddrs(h host.Host) []string {
	p2p := multiaddr.StringCast("/p2p/" + h.ID().String())
	out := make([]string, 0, len(h.Addrs()))
	for _, a := range h.Addrs() {
		out = append(out, a.Encapsulate(p2p).String())
	}
	return out
}

// halfLife returns a time roughly halfway to expiration. No floor: a relay that grants a
// short TTL means exactly that little time exists, and a floor here would wait PAST the
// expiration it's meant to beat — the wrong failure mode this patch exists to fix in the
// first place. Reserve()'s own network round-trip (and the 30s retry backoff on failure)
// already bound how often this can actually fire.
func halfLife(expiration time.Time) time.Time {
	half := time.Until(expiration) / 2
	if half < 0 {
		half = 0
	}
	return time.Now().Add(half)
}

// renewRelayReservation keeps a circuit-relay-v2 reservation on relay alive for the life of h.
// PATCH (2026-09-07, nakshatra): upstream's relayclient.Reserve() reserves ONCE and is never
// called again by anything in this file — a reservation silently expires (observed ~1hr TTL)
// after which the relay drops this node with no error logged anywhere; only the NEXT dial
// attempt through it fails, downstream, as NO_RESERVATION. This loop re-reserves at half the
// granted TTL and retries every 30s on failure (a relay that's briefly unreachable should not
// permanently strand this node) — see NAKSHATRA_INTEGRATION.md for why this departs from
// upstream's "vendored verbatim" claim.
//
// 2026-12-09: also re-reserve within seconds when the last connection to the relay drops (a relay
// restart forgets every reservation; waiting for the half-TTL timer left peers unreachable for up to
// ~30 min).
func renewRelayReservation(h host.Host, relay peer.AddrInfo, next time.Time) {
	wake := make(chan struct{}, 1)
	h.Network().Notify(&network.NotifyBundle{
		DisconnectedF: func(n network.Network, c network.Conn) {
			if c.RemotePeer() == relay.ID && len(n.ConnsToPeer(relay.ID)) == 0 {
				select {
				case wake <- struct{}{}:
				default:
				}
			}
		},
	})
	for {
		if wait := time.Until(next); wait > 0 {
			timer := time.NewTimer(wait)
			select {
			case <-timer.C:
			case <-wake:
				timer.Stop()
				log.Printf("relay %s disconnected; re-reserving", relay.ID)
				time.Sleep(relayReconnectDelay)
			}
		}
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		if err := h.Connect(ctx, relay); err != nil {
			cancel()
			log.Printf("relay renew %s: connect: %v (retrying in 30s)", relay.ID, err)
			next = time.Now().Add(30 * time.Second)
			continue
		}
		res, err := relayclient.Reserve(ctx, h, relay)
		cancel()
		if err != nil {
			log.Printf("relay renew %s: reserve: %v (retrying in 30s)", relay.ID, err)
			next = time.Now().Add(30 * time.Second)
			continue
		}
		h.ConnManager().Protect(relay.ID, "relay")
		log.Printf("RENEWED relay slot on %s (expires %s)", relay.ID, res.Expiration)
		next = halfLife(res.Expiration)
	}
}

// relayResourceManager is go-libp2p's default resource manager with a per-IP connection limit
// sized for a public relay (see relayServerConfig.connsPerIP).
func relayResourceManager(connsPerIP int) (network.ResourceManager, error) {
	if connsPerIP <= 0 {
		connsPerIP = defaultRelayConnsPerIP
	}
	limits := rcmgr.DefaultLimits
	libp2p.SetDefaultServiceLimits(&limits)
	return rcmgr.NewResourceManager(rcmgr.NewFixedLimiter(limits.AutoScale()),
		rcmgr.WithLimitPerSubnet(
			[]rcmgr.ConnLimitPerSubnet{{PrefixLength: 32, ConnCount: connsPerIP}},
			[]rcmgr.ConnLimitPerSubnet{
				{PrefixLength: 56, ConnCount: connsPerIP},
				{PrefixLength: 48, ConnCount: 8 * connsPerIP},
			}))
}

func validateRelayFlags(relay bool, allowFile string) error {
	if relay && allowFile == "" {
		return fmt.Errorf("-relay requires -relay-allow-file")
	}
	return nil
}

func main() {
	keyPath := flag.String("key", "", "path to persist the node key (keeps PeerId stable)")
	peerAddr := flag.String("peer", "", "self-test: dial this /p2p multiaddr and round-trip a frame")
	addrFile := flag.String("addrfile", "", "write this host's dial multiaddr here (for scripting)")
	listenAddr := flag.String("listen", "/ip4/0.0.0.0/tcp/0", "libp2p listen multiaddr; pin the port for cross-box reach, e.g. /ip4/0.0.0.0/tcp/29600")
	inbound := flag.String("inbound", "", "tunnel: dial this local engine addr (host:port) for each inbound libp2p stream")
	inboundAllowFile := flag.String("inbound-allow-file", "", "with -inbound: only these callers (newline PeerIds or 64-hex Ed25519 node public keys, same format as -relay-allow-file) may open a tunnel stream; missing/unreadable denies all. For an engine with NO auth of its own (e.g. Ollama) - activation workers authenticate callers themselves")
	requireDirectActivation := flag.Bool("require-direct-activation", false, "refuse inbound activation streams unless their libp2p connection is direct")
	allowRelayedActivation := flag.Bool("allow-relayed-activation", false, "allow inbound activation streams over a relay circuit; required for every relayed activation")
	nakdInbound := flag.String("nakd-inbound", "", "direct-only tunnel: dial this local nakd addr for each nakd libp2p stream")
	dialListen := flag.String("dial-listen", "", "listen on this user-only UNIX socket for direct-only DIAL and activation FORWARD requests")
	directWait := flag.Duration("direct-wait", defaultDirectWait, "maximum time to wait for a direct (non-relayed) connection")
	relayActivationFallback := flag.Bool("relay-activation-fallback", false, "after the direct wait, allow FORWARD activation streams over an existing relay circuit")
	var forwards stringList
	flag.Var(&forwards, "forward", "tunnel: localAddr=peerMultiaddr — listen localAddr, carry each conn to the peer (repeatable)")
	size := flag.Int("size", 1<<20, "self-test frame size in bytes (default 1 MiB)")
	relaySvc := flag.Bool("relay", false, "run as a circuit-relay-v2 server (public rendezvous for NAT'd nodes)")
	relayCircuitBytes := flag.Int64("relay-circuit-bytes", defaultRelayCircuitBytes, "maximum bytes in each direction of one relayed connection")
	relayCircuitDuration := flag.Duration("relay-circuit-duration", defaultRelayCircuitDuration, "maximum duration of one relayed connection")
	relayMaxCircuits := flag.Int("relay-max-circuits", defaultRelayMaxCircuits, "maximum concurrent relayed connections in total")
	relayCircuitsPerPeer := flag.Int("relay-circuits-per-peer", defaultRelayCircuitsPerPeer, "maximum concurrent relayed connections per peer")
	relayDailyBytes := flag.Int64("relay-daily-bytes", defaultRelayDailyBytes, "global UTC-day relay traffic budget, charged as admitted bidirectional circuit caps")
	relayPeerDailyBytes := flag.Int64("relay-peer-daily-bytes", defaultRelayPeerDailyBytes, "per-peer UTC-day relay traffic budget, charged as admitted bidirectional circuit caps")
	relayAllowFile := flag.String("relay-allow-file", "", "newline list of relay-admitted PeerIds or 64-hex Ed25519 node public keys; missing/unreadable denies all")
	relayStatePath := flag.String("relay-state", "", "persistent relay budget state (default: <key>.relay-state.json)")
	relayConnsPerIP := flag.Int("relay-conns-per-ip", defaultRelayConnsPerIP, "connections the relay accepts from one public IPv4 address (IPv6 /56); go-libp2p's default of 8 is too low for a household or campus NAT")
	relaysCSV := flag.String("relays", "", "comma-separated relay /p2p multiaddrs to use when behind NAT")
	useQuic := flag.Bool("quic", false, "also listen on QUIC (udp) — better hole-punching + lossy links")
	announce := flag.String("announce", "", "advertise this public multiaddr ahead of auto-detected ones (e.g. /ip4/PUBIP/tcp/PORT)")
	prove := flag.String("prove", "", "identity binding: sign this challenge with the node key; print PEERID + SIG")
	verify := flag.String("verify", "", "identity binding: verify a proof 'peerid,nonce,b64sig' -> OK/FAIL (reference for c0mpute)")
	flag.Parse()
	if *relaySvc && *relayStatePath == "" {
		if *keyPath != "" {
			*relayStatePath = *keyPath + ".relay-state.json"
		} else {
			*relayStatePath = "relay-state.json"
		}
	}
	if err := validateRelayFlags(*relaySvc, *relayAllowFile); err != nil {
		log.Fatal(err)
	}
	if *dialListen != "" {
		if *directWait <= 0 {
			log.Fatalf("direct-wait must be positive")
		}
	}

	// Identity-binding verify: prove a PeerId controls its key, from (peerid, nonce, sig)
	// alone — no node key needed. This is the check c0mpute runs (ported to TS) before it
	// records PeerId <-> account. ed25519 PeerIds embed the public key, so the verifier
	// needs nothing but the proof.
	if *verify != "" {
		p := strings.SplitN(*verify, ",", 3)
		if len(p) != 3 {
			log.Fatalf("verify wants 'peerid,nonce,b64sig'")
		}
		pid, err := peer.Decode(p[0])
		if err != nil {
			log.Fatalf("peerid: %v", err)
		}
		pub, err := pid.ExtractPublicKey()
		if err != nil {
			log.Fatalf("extract pubkey from peerid: %v", err)
		}
		sig, err := base64.StdEncoding.DecodeString(p[2])
		if err != nil {
			log.Fatalf("sig: %v", err)
		}
		ok, _ := pub.Verify([]byte(p[1]), sig)
		fmt.Printf("VERIFY %v\n", ok)
		return
	}

	priv, err := loadOrCreateKey(*keyPath)
	if err != nil {
		log.Fatalf("key: %v", err)
	}

	// Identity-binding proof: sign a challenge nonce with the node key. The node-agent
	// sends {PEERID, SIG} to c0mpute alongside its cwt_ token; c0mpute verifies the sig
	// against the PeerId and records PeerId <-> account. Pure crypto — knows nothing of c0mpute.
	if *prove != "" {
		pid, err := peer.IDFromPublicKey(priv.GetPublic())
		if err != nil {
			log.Fatalf("peerid: %v", err)
		}
		sig, err := priv.Sign([]byte(*prove))
		if err != nil {
			log.Fatalf("sign: %v", err)
		}
		fmt.Printf("PEERID %s\nSIG %s\n", pid, base64.StdEncoding.EncodeToString(sig))
		return
	}
	var staticRelays []peer.AddrInfo
	for _, s := range strings.Split(*relaysCSV, ",") {
		if s = strings.TrimSpace(s); s == "" {
			continue
		}
		ma, err := multiaddr.NewMultiaddr(s)
		if err != nil {
			log.Fatalf("bad -relays entry %q: %v", s, err)
		}
		ai, err := peer.AddrInfoFromP2pAddr(ma)
		if err != nil {
			log.Fatalf("bad -relays entry %q: %v", s, err)
		}
		staticRelays = append(staticRelays, *ai)
	}
	dialPolicy, err := newOutboundDialPolicy(staticRelays, forwards, *peerAddr)
	if err != nil {
		log.Fatal(err)
	}
	var relayConfig *relayServerConfig
	if *relaySvc {
		relayConfig = &relayServerConfig{
			circuitBytes: *relayCircuitBytes, circuitDuration: *relayCircuitDuration,
			maxCircuits: *relayMaxCircuits, circuitsPerPeer: *relayCircuitsPerPeer,
			dailyBytes: *relayDailyBytes, peerDailyBytes: *relayPeerDailyBytes,
			allowFile: *relayAllowFile, statePath: *relayStatePath,
			connsPerIP: *relayConnsPerIP,
		}
		log.Printf("relay caps: bytes=%d/direction duration=%s total=%d per-peer=%d daily-bytes=%d peer-daily-bytes=%d state=%s",
			relayConfig.circuitBytes, relayConfig.circuitDuration, relayConfig.maxCircuits,
			relayConfig.circuitsPerPeer, relayConfig.dailyBytes, relayConfig.peerDailyBytes, relayConfig.statePath)
	}
	h, err := newHost(priv, *listenAddr, natOpts{quic: *useQuic, relayService: *relaySvc, announce: *announce, staticRelays: staticRelays, dialPolicy: dialPolicy, relayConfig: relayConfig})
	if err != nil {
		log.Fatalf("host: %v", err)
	}
	defer h.Close()
	log.Printf("peer id: %s", h.ID())
	addrs := fullAddrs(h)
	for _, a := range addrs {
		fmt.Printf("ADDR %s\n", a)
	}
	if *addrFile != "" {
		pick := addrs[0]
		for _, a := range addrs {
			if strings.Contains(a, "127.0.0.1") {
				pick = a
				break
			}
		}
		if err := os.WriteFile(*addrFile, []byte(pick), 0o644); err != nil {
			log.Fatalf("addrfile: %v", err)
		}
	}

	go monitorConns(h) // log RELAY vs DIRECT connections so we can watch DCUtR upgrade

	// NAT'd node: explicitly reserve a slot on each relay and keep the connection
	// protected, so the relay can forward inbound connections to us. Clear errors,
	// no autorelay guesswork.
	for _, relay := range staticRelays {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		if err := h.Connect(ctx, relay); err != nil {
			log.Printf("relay connect %s: %v", relay.ID, err)
			cancel()
			go renewRelayReservation(h, relay, time.Now().Add(30*time.Second))
			continue
		}
		res, err := relayclient.Reserve(ctx, h, relay)
		cancel()
		if err != nil {
			log.Printf("relay reserve %s: %v", relay.ID, err)
			go renewRelayReservation(h, relay, time.Now().Add(30*time.Second))
			continue
		}
		h.ConnManager().Protect(relay.ID, "relay")
		log.Printf("RESERVED relay slot on %s (expires %s)", relay.ID, res.Expiration)
		go renewRelayReservation(h, relay, halfLife(res.Expiration))
	}

	// Tunnel mode: a transparent TCP<->libp2p bridge. The engine keeps its own socket
	// code and just talks to localhost; the sidecar carries each connection to/from the
	// right ring neighbour over libp2p. This is what replaces wire.py's TCP.
	if *inbound != "" || *nakdInbound != "" || *dialListen != "" || len(forwards) > 0 {
		if *inbound != "" {
			var callers *relayAllowlist
			if *inboundAllowFile != "" {
				callers = &relayAllowlist{path: *inboundAllowFile}
			}
			runInboundGated(h, *inbound, *requireDirectActivation, *allowRelayedActivation, callers)
		}
		if *nakdInbound != "" {
			runNakdInbound(h, *nakdInbound)
		}
		if *dialListen != "" {
			ln, err := listenDialSocket(*dialListen)
			if err != nil {
				log.Fatalf("dial-listen %s: %v", *dialListen, err)
			}
			go serveDialListener(h, ln, staticRelays, *directWait, dialPolicy, *relayActivationFallback)
		}
		for _, f := range forwards {
			pp := strings.SplitN(f, "=", 2)
			if len(pp) != 2 {
				log.Fatalf("bad -forward %q (want localAddr=peerMultiaddr)", f)
			}
			go runForward(h, pp[0], pp[1], staticRelays, dialPolicy, *directWait, *relayActivationFallback)
		}
		if *allowRelayedActivation || *relayActivationFallback {
			log.Printf("tunnel up (inbound=%q require-direct-activation=%v allow-relayed-activation=%v nakd-inbound=%q dial-listen=%q relay-activation-fallback=%v forwards=%v)", *inbound, *requireDirectActivation, *allowRelayedActivation, *nakdInbound, *dialListen, *relayActivationFallback, []string(forwards))
		} else {
			log.Printf("tunnel up (inbound=%q require-direct-activation=%v nakd-inbound=%q dial-listen=%q forwards=%v)", *inbound, *requireDirectActivation, *nakdInbound, *dialListen, []string(forwards))
		}
		select {}
	}

	// Self-test dialer: connect by multiaddr, round-trip a frame, verify it byte-for-byte.
	// libp2p's Noise handshake guarantees the peer holds the key in the multiaddr.
	if *peerAddr != "" {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		maddr, err := multiaddr.NewMultiaddr(*peerAddr)
		if err != nil {
			log.Fatalf("bad -peer: %v", err)
		}
		info, err := peer.AddrInfoFromP2pAddr(maddr)
		if err != nil {
			log.Fatalf("bad -peer: %v", err)
		}
		if err := h.Connect(ctx, *info); err != nil {
			log.Fatalf("connect: %v", err)
		}
		s, err := openReadyActivationStream(h, info.ID, staticRelays, dialPolicy,
			*directWait, *relayActivationFallback)
		if err != nil {
			log.Fatalf("stream: %v", err)
		}
		defer s.Close()
		log.Printf("connected to %s (key-authenticated)", s.Conn().RemotePeer())

		blob := make([]byte, *size)
		if _, err := rand.Read(blob); err != nil {
			log.Fatalf("rand: %v", err)
		}
		start := time.Now()
		if err := writeFrame(s, blob); err != nil {
			log.Fatalf("send: %v", err)
		}
		got, err := readFrame(s)
		if err != nil {
			log.Fatalf("recv: %v", err)
		}
		rtt := time.Since(start)
		if !bytes.Equal(got, blob) {
			log.Fatalf("ROUND-TRIP MISMATCH: sent %d bytes, got %d", len(blob), len(got))
		}
		fmt.Printf("ROUND-TRIP OK: %d bytes echoed by %s in %v\n", len(blob), s.Conn().RemotePeer(), rtt)
		return
	}

	// Self-test listener: echo any frame back to the sender (connectivity check).
	h.SetStreamHandler(activationProto, func(s network.Stream) {
		defer s.Close()
		b, err := readFrame(s)
		if err != nil {
			log.Printf("recv: %v", err)
			return
		}
		log.Printf("recv %d bytes from %s", len(b), s.Conn().RemotePeer())
		if err := writeFrame(s, b); err != nil {
			log.Printf("send: %v", err)
		}
	})
	log.Printf("listening; start a second sidecar with -peer <one of the ADDR lines above>")
	select {} // serve until killed
}

// openStream dials a peer by multiaddr and opens an activation stream. The static -forward
// production path uses the same direct-first policy as dynamic FORWARD: limited relay streams are
// impossible unless the operator explicitly set -relay-activation-fallback.
func openStream(h host.Host, peerAddr string, relays []peer.AddrInfo, policy *outboundDialPolicy,
	directWait time.Duration, allowRelayed bool) (network.Stream, error) {
	maddr, err := multiaddr.NewMultiaddr(peerAddr)
	if err != nil {
		return nil, err
	}
	info, err := peer.AddrInfoFromP2pAddr(maddr)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	// Seed the peerstore and make the explicit address the first direct attempt, but do not make
	// that one address authoritative. The bounded selector below may still rendezvous through an
	// operator-configured relay, wait for DCUtR/a learned direct address, and finally use the
	// limited connection when relay fallback was explicitly enabled.
	_ = h.Connect(ctx, *info)
	return openReadyActivationStream(h, info.ID, relays, policy, directWait, allowRelayed)
}

// listenDialSocket keeps the peer-dial primitive scoped to this Unix uid. The containing directory
// is private, must be owned by us, and the socket itself is mode 0600. Refuse pre-existing non-socket
// paths rather than unlinking an arbitrary file selected through configuration.
func listenDialSocket(path string) (net.Listener, error) {
	if path == "" || !filepath.IsAbs(path) {
		return nil, fmt.Errorf("want an absolute UNIX socket path")
	}
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return nil, fmt.Errorf("create socket directory: %w", err)
	}
	info, err := os.Lstat(dir)
	if err != nil {
		return nil, fmt.Errorf("inspect socket directory: %w", err)
	}
	stat, ok := info.Sys().(*syscall.Stat_t)
	if !ok || info.Mode()&os.ModeSymlink != 0 || !info.IsDir() {
		return nil, fmt.Errorf("socket directory is not a real directory")
	}
	if int(stat.Uid) != os.Getuid() {
		return nil, fmt.Errorf("socket directory is owned by uid %d, not us", stat.Uid)
	}
	if err := os.Chmod(dir, 0o700); err != nil {
		return nil, fmt.Errorf("make socket directory private: %w", err)
	}
	if old, err := os.Lstat(path); err == nil {
		oldStat, owned := old.Sys().(*syscall.Stat_t)
		if old.Mode()&os.ModeSocket == 0 || !owned || int(oldStat.Uid) != os.Getuid() {
			return nil, fmt.Errorf("refusing to replace non-owned/non-socket path")
		}
		if err := os.Remove(path); err != nil {
			return nil, fmt.Errorf("remove stale socket: %w", err)
		}
	} else if !os.IsNotExist(err) {
		return nil, fmt.Errorf("inspect socket path: %w", err)
	}
	ln, err := net.Listen("unix", path)
	if err != nil {
		return nil, err
	}
	if err := os.Chmod(path, 0o600); err != nil {
		ln.Close()
		_ = os.Remove(path)
		return nil, fmt.Errorf("make socket private: %w", err)
	}
	return ln, nil
}

func parseDialLine(line []byte) (peer.ID, error) {
	op, p, err := parseControlLine(line)
	if err != nil {
		return "", err
	}
	if op != "DIAL" {
		return "", fmt.Errorf("want DIAL <peerid>")
	}
	return p, nil
}

func parseControlLine(line []byte) (string, peer.ID, error) {
	if len(line) > maxDialLine {
		return "", "", fmt.Errorf("control line too long")
	}
	line = bytes.TrimSuffix(line, []byte("\n"))
	line = bytes.TrimSuffix(line, []byte("\r"))
	parts := bytes.SplitN(line, []byte(" "), 2)
	if len(parts) != 2 || len(parts[1]) == 0 {
		return "", "", fmt.Errorf("want DIAL or FORWARD followed by a peer id")
	}
	op, value := string(parts[0]), string(parts[1])
	if op != "DIAL" && op != "FORWARD" {
		return "", "", fmt.Errorf("want DIAL or FORWARD")
	}
	if strings.ContainsAny(value, " \t\r\n") {
		return "", "", fmt.Errorf("want one peer id")
	}
	p, err := peer.Decode(value)
	if err != nil {
		return "", "", fmt.Errorf("bad peer id: %w", err)
	}
	return op, p, nil
}

func writeDialError(w io.Writer, err error) {
	reason := strings.NewReplacer("\r", " ", "\n", " ").Replace(err.Error())
	if len(reason) > 300 {
		reason = reason[:300]
	}
	_, _ = fmt.Fprintf(w, "ERR %s\n", reason)
}

func directPathAllowed(limited bool, remoteAddr string) bool {
	return !limited && !strings.Contains(remoteAddr, "p2p-circuit")
}

func isDirectConn(c network.Conn) bool {
	return directPathAllowed(c.Stat().Limited, c.RemoteMultiaddr().String())
}

func activationPathAllowed(_ bool, allowRelayed, limited bool, remoteAddr string) bool {
	// requireDirect controls the direct-path preference/policy, but never authorizes a relay.
	// Every relayed inbound activation requires the worker's independent explicit opt-in.
	return directPathAllowed(limited, remoteAddr) || allowRelayed
}

func directConn(h host.Host, p peer.ID) network.Conn {
	for _, c := range h.Network().ConnsToPeer(p) {
		if isDirectConn(c) {
			return c
		}
	}
	return nil
}

func relayedConn(h host.Host, p peer.ID) network.Conn {
	for _, c := range h.Network().ConnsToPeer(p) {
		if !isDirectConn(c) {
			return c
		}
	}
	return nil
}

// preferredDirectDialAddrs selects the peer's safe, non-relay IP endpoints and puts
// same-LAN addresses first, then globally routable IPv6, then other public IPs. DNS
// names are intentionally omitted: without resolving them first we could not uphold
// the rule that this path never dials a peer-supplied loopback or link-local endpoint.
func preferredDirectDialAddrs(addrs []multiaddr.Multiaddr) []multiaddr.Multiaddr {
	out := make([]multiaddr.Multiaddr, 0, len(addrs))
	for _, addr := range addrs {
		if !safeDirectDialAddr(addr) {
			continue
		}
		out = append(out, addr)
	}
	sort.SliceStable(out, func(i, j int) bool {
		pi, pj := directDialPriority(out[i]), directDialPriority(out[j])
		if pi != pj {
			return pi < pj
		}
		return out[i].String() < out[j].String()
	})
	if len(out) > maxDirectDialAddrs {
		out = out[:maxDirectDialAddrs]
	}
	return out
}

// testAllowLoopbackDirectDials is set ONLY by tests that run two hosts on 127.0.0.1; production never
// sets it, so peer-supplied loopback endpoints stay undialable.
var testAllowLoopbackDirectDials = false

func safeDirectDialAddr(addr multiaddr.Multiaddr) bool {
	if _, err := addr.ValueForProtocol(multiaddr.P_CIRCUIT); err == nil {
		return false
	}
	ip, err := manet.ToIP(addr)
	if err == nil && testAllowLoopbackDirectDials && ip.IsLoopback() {
		return true
	}
	return err == nil && safeOutboundIP(ip)
}

// removeUnsafeDirectDialAddrs makes the safety filter effective inside go-libp2p too:
// Host.Connect absorbs the supplied AddrInfo but the swarm ultimately reads every address
// already in the peerstore. Circuit addresses stay for rendezvous; unsafe direct endpoints do not.
func removeUnsafeDirectDialAddrs(h host.Host, p peer.ID) {
	for _, addr := range h.Peerstore().Addrs(p) {
		if _, err := addr.ValueForProtocol(multiaddr.P_CIRCUIT); err == nil {
			continue
		}
		if !safeDirectDialAddr(addr) {
			h.Peerstore().SetAddr(p, addr, 0)
		}
	}
}

func directDialPriority(addr multiaddr.Multiaddr) int {
	if manet.IsPrivateAddr(addr) {
		return 0
	}
	if _, err := addr.ValueForProtocol(multiaddr.P_IP6); err == nil && manet.IsPublicAddr(addr) {
		return 1
	}
	return 2
}

func directPathKind(addr multiaddr.Multiaddr) string {
	if manet.IsPrivateAddr(addr) {
		return "lan"
	}
	if _, err := addr.ValueForProtocol(multiaddr.P_IP6); err == nil && manet.IsPublicAddr(addr) {
		return "ipv6"
	}
	return "punched"
}

// retryDirectDials complements DCUtR. Once the relay connection's Identify exchange has
// populated the peerstore, explicitly try those advertised LAN/global-IPv6 addresses.
// WithForceDirectDial prevents an existing limited relay connection from satisfying Connect.
func retryDirectDialAttempts(
	ctx context.Context,
	p peer.ID,
	maxAttempts int,
	directConnected func() bool,
	addresses func() []multiaddr.Multiaddr,
	connect func(context.Context, peer.AddrInfo) error,
) {
	for attempt := 0; attempt < maxAttempts; {
		if directConnected() || ctx.Err() != nil {
			return
		}
		addrs := preferredDirectDialAddrs(addresses())
		if len(addrs) == 0 {
			if !waitForDirectRetry(ctx) {
				return
			}
			continue
		}
		attemptTimeout := directDialAttemptMax
		if deadline, ok := ctx.Deadline(); ok {
			remaining := time.Until(deadline)
			if remaining <= 0 {
				return
			}
			share := remaining / time.Duration(maxAttempts-attempt)
			if share < attemptTimeout {
				attemptTimeout = share
			}
		}
		attemptCtx, cancel := context.WithTimeout(ctx, attemptTimeout)
		_ = connect(network.WithForceDirectDial(attemptCtx, forceDirectReason), peer.AddrInfo{ID: p, Addrs: addrs})
		cancel()
		attempt++
		if attempt == maxAttempts || directConnected() {
			return
		}
		if !waitForDirectRetry(ctx) {
			return
		}
	}
}

func waitForDirectRetry(ctx context.Context) bool {
	timer := time.NewTimer(directDialRetryDelay)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

func retryDirectDials(ctx context.Context, h host.Host, p peer.ID, maxAttempts int, policy *outboundDialPolicy) {
	connect := h.Connect
	if policy != nil {
		connect = func(ctx context.Context, info peer.AddrInfo) error {
			return policy.withDialCandidates(info.ID, info.Addrs, func() error {
				return h.Connect(ctx, info)
			})
		}
	}
	retryDirectDialAttempts(
		ctx,
		p,
		maxAttempts,
		func() bool { return directConn(h, p) != nil },
		func() []multiaddr.Multiaddr { return h.Peerstore().Addrs(p) },
		connect,
	)
}

// addRelayCircuitAddrs teaches the host how to reach p through each configured relay. waitDirect
// uses the circuit only to rendezvous and waits for DCUtR to produce a separate direct connection;
// an activation caller may explicitly choose the established limited connection after that wait.
func addRelayCircuitAddrs(h host.Host, p peer.ID, relays []peer.AddrInfo) []multiaddr.Multiaddr {
	var added []multiaddr.Multiaddr
	for _, relay := range relays {
		for _, addr := range relay.Addrs {
			full := addr.Encapsulate(multiaddr.StringCast("/p2p/" + relay.ID.String()))
			full = full.Encapsulate(multiaddr.StringCast("/p2p-circuit/p2p/" + p.String()))
			info, err := peer.AddrInfoFromP2pAddr(full)
			if err == nil {
				h.Peerstore().AddAddrs(p, info.Addrs, peerstore.TempAddrTTL)
				added = append(added, info.Addrs...)
			}
		}
	}
	return added
}

// knownDirectAddrs returns the peer's safe, non-circuit addresses already in the peerstore.
func knownDirectAddrs(h host.Host, p peer.ID) []multiaddr.Multiaddr {
	return preferredDirectDialAddrs(h.Peerstore().Addrs(p))
}

// tryKnownDirect makes one bounded direct dial to addresses the peerstore already holds, so a
// reconnect does not spend a relay rendezvous circuit. Returns true when a direct conn exists.
func tryKnownDirect(ctx context.Context, h host.Host, p peer.ID, policy *outboundDialPolicy, window time.Duration) bool {
	known := knownDirectAddrs(h, p)
	if len(known) == 0 {
		return false
	}
	attemptCtx, cancel := context.WithTimeout(ctx, window)
	defer cancel()
	connect := func() error { return h.Connect(attemptCtx, peer.AddrInfo{ID: p, Addrs: known}) }
	if policy != nil {
		_ = policy.withDialCandidates(p, known, connect)
	} else {
		_ = connect()
	}
	return directConn(h, p) != nil
}

// closeIdleRelayedConns closes relayed connections to p that carry no streams, once a direct one
// exists. The relay settles a circuit only when it closes, and it holds the circuit's full byte cap
// until then; a rendezvous circuit left open after DCUtR succeeded kept 128 MiB of the peer's daily
// relay budget for up to the circuit's 6 h life (observed 2026-12-09).
func closeIdleRelayedConns(h host.Host, p peer.ID) int {
	if directConn(h, p) == nil {
		return 0
	}
	closed := 0
	for _, c := range h.Network().ConnsToPeer(p) {
		if !isDirectConn(c) && len(c.GetStreams()) == 0 {
			_ = c.Close()
			closed++
		}
	}
	return closed
}

// settleRelayedConns retries closeIdleRelayedConns briefly: the hole-punch stream may still be open
// on the relayed connection at the moment the direct one appears.
func settleRelayedConns(h host.Host, p peer.ID) {
	for _, d := range []time.Duration{0, 2 * time.Second, 10 * time.Second} {
		time.Sleep(d)
		if relayedConn(h, p) == nil {
			return
		}
		closeIdleRelayedConns(h, p)
	}
}

func waitDirect(ctx context.Context, h host.Host, p peer.ID, relays []peer.AddrInfo, policy *outboundDialPolicy) error {
	if directConn(h, p) != nil {
		if relayedConn(h, p) != nil {
			go settleRelayedConns(h, p)
		}
		return nil
	}
	removeUnsafeDirectDialAddrs(h, p)
	if tryKnownDirect(ctx, h, p, policy, knownDirectFirst) {
		return nil
	}
	if ctx.Err() != nil {
		return fmt.Errorf("no direct connection before timeout")
	}
	circuitAddrs := addRelayCircuitAddrs(h, p, relays)
	removeUnsafeDirectDialAddrs(h, p)
	dialCtx, cancelDials := context.WithCancel(ctx)
	defer cancelDials()
	directAttempts := directDialRetries
	if len(circuitAddrs) > 0 {
		directAttempts-- // the bounded relay rendezvous is this DIAL request's first attempt
		// Only routes derived from operator-configured relays enter this bounded first
		// attempt. The remaining two attempts can use newly identified direct addresses.
		go func() {
			attemptCtx, cancel := context.WithTimeout(dialCtx, directDialAttemptMax)
			defer cancel()
			connect := func() error { return h.Connect(attemptCtx, peer.AddrInfo{ID: p, Addrs: circuitAddrs}) }
			var err error
			if policy != nil {
				err = policy.withDialCandidates(p, circuitAddrs, connect)
			} else {
				err = connect()
			}
			if err != nil && dialCtx.Err() == nil {
				log.Printf("relay rendezvous %s: %v", p, err)
			}
		}()
	}
	go retryDirectDials(dialCtx, h, p, directAttempts, policy)
	tick := time.NewTicker(50 * time.Millisecond)
	defer tick.Stop()
	for {
		if directConn(h, p) != nil {
			go settleRelayedConns(h, p)
			return nil
		}
		select {
		case <-ctx.Done():
			return fmt.Errorf("no direct connection before timeout")
		case <-tick.C:
		}
	}
}

func openDirectNakdStream(ctx context.Context, h host.Host, p peer.ID, relays []peer.AddrInfo, policy *outboundDialPolicy) (network.Stream, error) {
	return openDirectStream(ctx, h, p, relays, policy, nakdProto)
}

// openDirectActivationStream deliberately differs from openActivationStream: dynamic inference
// forwards may use a relay circuit to rendezvous for DCUtR, but activation bytes never traverse it.
func openDirectActivationStream(ctx context.Context, h host.Host, p peer.ID, relays []peer.AddrInfo, policy *outboundDialPolicy) (network.Stream, error) {
	return openDirectStream(ctx, h, p, relays, policy, activationProto)
}

func waitActivationPath(ctx context.Context, h host.Host, p peer.ID, relays []peer.AddrInfo, policy *outboundDialPolicy, allowRelayed bool) (bool, error) {
	err := waitDirect(ctx, h, p, relays, policy)
	if err == nil {
		return false, nil
	}
	if allowRelayed && relayedConn(h, p) != nil {
		return true, nil
	}
	return false, err
}

func openReadyActivationStream(h host.Host, p peer.ID, relays []peer.AddrInfo, policy *outboundDialPolicy, directWait time.Duration, allowRelayed bool) (network.Stream, error) {
	if directConn(h, p) != nil {
		ctx, cancel := context.WithTimeout(context.Background(), directWait)
		defer cancel()
		return openDirectStream(ctx, h, p, relays, policy, activationProto)
	}
	openRelay := func() (network.Stream, error) {
		ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
		defer cancel()
		s, err := openActivationStream(ctx, p, h.NewStream)
		if err != nil {
			return nil, err
		}
		return s, nil
	}
	ctx, cancel := context.WithTimeout(context.Background(), directWait)
	defer cancel()
	relayed, err := waitActivationPath(ctx, h, p, relays, policy, allowRelayed)
	if err != nil {
		return nil, err
	}
	if relayed {
		return openRelay()
	}
	streamCtx, streamCancel := context.WithTimeout(context.Background(), directWait)
	defer streamCancel()
	return openDirectStream(streamCtx, h, p, relays, policy, activationProto)
}

func relayVia(addr multiaddr.Multiaddr) string {
	if value, err := addr.ValueForProtocol(multiaddr.P_P2P); err == nil && value != "" {
		return value
	}
	return addr.String()
}

func openDirectStream(ctx context.Context, h host.Host, p peer.ID, relays []peer.AddrInfo, policy *outboundDialPolicy, proto protocol.ID) (network.Stream, error) {
	if err := waitDirect(ctx, h, p, relays, policy); err != nil {
		return nil, err
	}
	// Unlike openActivationStream, this intentionally does NOT call WithAllowLimitedConn. A relay
	// circuit is a limited/transient connection and may rendezvous DCUtR, but may never carry this
	// direct-only stream's data.
	s, err := h.NewStream(ctx, p, proto)
	if err != nil {
		return nil, err
	}
	if !isDirectConn(s.Conn()) {
		s.Reset()
		return nil, fmt.Errorf("libp2p selected a relayed connection")
	}
	return s, nil
}

type dynamicForward struct {
	peer     peer.ID
	listener interface {
		net.Listener
		SetDeadline(time.Time) error
	}
	lastUsed        time.Time
	active          int
	relayConnID     string
	relayGeneration uint64
	upgradeActive   bool
	ctx             context.Context
	cancel          context.CancelFunc

	// Accept must be atomic with the active-count transition. The evictor
	// pauses the accept loop and takes this same lock before it decides that
	// active==0, so a connection returned by Accept can never be evicted in
	// the gap before it is counted.
	acceptMu     sync.Mutex
	pauseMu      sync.Mutex
	acceptPaused bool
	pauseCond    *sync.Cond
}

// forwardManager owns the bounded, per-PeerId loopback listeners returned by FORWARD. Entries with
// live TCP clients are never evicted; the least-recently-used idle entry makes room at the cap.
type forwardManager struct {
	host       host.Host
	relays     []peer.AddrInfo
	directWait time.Duration
	policy     *outboundDialPolicy
	allowRelay bool

	// cacheMu serializes get/evict/close operations. mu protects entry state
	// and stays available to an Accept that is completing while eviction waits
	// on that forward's acceptMu.
	cacheMu     sync.Mutex
	mu          sync.Mutex
	entries     map[peer.ID]*dynamicForward
	selecting   map[peer.ID]*forwardSelection
	closed      bool
	ctx         context.Context
	cancel      context.CancelFunc
	notifiee    *network.NotifyBundle
	upgradeWG   sync.WaitGroup
	lifecycleWG sync.WaitGroup
	now         func() time.Time
	listen      func(network, address string) (net.Listener, error)
	selectPath  func(context.Context, peer.ID) (bool, error)
}

type forwardSelection struct {
	done chan struct{}
	addr string
	err  error
}

type networkWithDone interface {
	Done() <-chan struct{}
}

func newForwardManager(h host.Host, relays []peer.AddrInfo, directWait time.Duration, policy *outboundDialPolicy, allowRelay bool) *forwardManager {
	ctx, cancel := context.WithCancel(context.Background())
	m := &forwardManager{
		host: h, relays: relays, directWait: directWait, policy: policy, allowRelay: allowRelay,
		entries: make(map[peer.ID]*dynamicForward), selecting: make(map[peer.ID]*forwardSelection),
		ctx: ctx, cancel: cancel, now: time.Now, listen: net.Listen,
	}
	m.selectPath = func(ctx context.Context, p peer.ID) (bool, error) {
		return waitActivationPath(ctx, m.host, p, m.relays, m.policy, m.allowRelay)
	}
	if h == nil {
		return m
	}
	m.notifiee = &network.NotifyBundle{
		ConnectedF:    func(_ network.Network, c network.Conn) { m.connected(c) },
		DisconnectedF: func(_ network.Network, c network.Conn) { m.disconnected(c) },
	}
	h.Network().Notify(m.notifiee)
	if lifecycle, ok := h.Network().(networkWithDone); ok {
		m.lifecycleWG.Add(1)
		go func() {
			defer m.lifecycleWG.Done()
			select {
			case <-lifecycle.Done():
				m.cancel()
			case <-m.ctx.Done():
			}
		}()
	}
	return m
}

func (m *forwardManager) get(p peer.ID) (string, error) {
	return m.getReady(p, nil)
}

// getReady returns the stable loopback listener for p and, when relay is non-nil, binds readiness
// to that exact live relay connection. A disconnect or a later direct connection invalidates the
// binding, so an accepted TCP connection cannot rely on readiness from an expired circuit.
func (m *forwardManager) getReady(p peer.ID, relay network.Conn) (string, error) {
	m.cacheMu.Lock()
	defer m.cacheMu.Unlock()

	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return "", fmt.Errorf("forward manager is closed")
	}
	if f := m.entries[p]; f != nil {
		f.lastUsed = m.now()
		if relay != nil {
			m.bindRelayLocked(f, relay)
		}
		addr := f.listener.Addr().String()
		m.mu.Unlock()
		if relay != nil {
			m.startDirectUpgrade(f)
		}
		return addr, nil
	}
	full := len(m.entries) >= maxDynamicForwards
	m.mu.Unlock()
	if full {
		if err := m.evictIdle(); err != nil {
			return "", err
		}
	}
	ln, err := m.listen("tcp4", "127.0.0.1:0")
	if err != nil {
		return "", fmt.Errorf("listen for forward: %w", err)
	}
	deadlineLn, ok := ln.(interface {
		net.Listener
		SetDeadline(time.Time) error
	})
	if !ok {
		_ = ln.Close()
		return "", fmt.Errorf("listen for forward: listener cannot interrupt Accept")
	}
	forwardCtx, cancelForward := context.WithCancel(m.ctx)
	f := &dynamicForward{
		peer: p, listener: deadlineLn,
		ctx: forwardCtx, cancel: cancelForward,
	}
	if relay != nil {
		m.bindRelayLocked(f, relay)
	}
	f.pauseCond = sync.NewCond(&f.pauseMu)
	m.mu.Lock()
	f.lastUsed = m.now()
	m.entries[p] = f
	m.mu.Unlock()
	// Keep the connection(s) to a forwarded peer out of connection-manager trimming while the
	// forward exists, so the next request reuses them instead of reconnecting (see knownDirectFirst).
	if m.host != nil {
		m.host.ConnManager().Protect(p, forwardProtectTag)
	}
	go m.accept(f)
	if relay != nil {
		m.startDirectUpgrade(f)
	}
	log.Printf("FORWARD %s: loopback listener %s", p, ln.Addr())
	return ln.Addr().String(), nil
}

// prepare completes path selection before FORWARD replies. A previously selected relay path is a
// per-peer negative cache for direct reachability: later FORWARD requests return immediately while
// startDirectUpgrade keeps DCUtR/direct dials alive in the background.
func (m *forwardManager) prepare(p peer.ID) (string, error) {
	if addr, ok := m.cachedReady(p); ok {
		return addr, nil
	}

	m.mu.Lock()
	if selection := m.selecting[p]; selection != nil {
		m.mu.Unlock()
		select {
		case <-selection.done:
			return selection.addr, selection.err
		case <-m.ctx.Done():
			return "", m.ctx.Err()
		}
	}
	if f := m.entries[p]; f != nil {
		ready := m.host == nil || directConn(m.host, p) != nil || m.relayBindingLiveLocked(f)
		if ready {
			f.lastUsed = m.now()
			addr := f.listener.Addr().String()
			m.mu.Unlock()
			return addr, nil
		}
	}
	selection := &forwardSelection{done: make(chan struct{})}
	m.selecting[p] = selection
	m.mu.Unlock()

	selection.addr, selection.err = m.prepareCold(p)
	m.mu.Lock()
	delete(m.selecting, p)
	close(selection.done)
	m.mu.Unlock()
	return selection.addr, selection.err
}

func (m *forwardManager) cachedReady(p peer.ID) (string, bool) {
	if m.host == nil {
		m.mu.Lock()
		f := m.entries[p]
		m.mu.Unlock()
		if f == nil {
			return "", false
		}
		addr, err := m.getReady(p, nil)
		return addr, err == nil
	}
	if directConn(m.host, p) != nil {
		m.mu.Lock()
		f := m.entries[p]
		m.mu.Unlock()
		if f != nil {
			addr, err := m.getReady(p, nil)
			return addr, err == nil
		}
		return "", false
	}
	m.mu.Lock()
	f := m.entries[p]
	ready := f != nil && m.relayBindingLiveLocked(f)
	m.mu.Unlock()
	if !ready {
		return "", false
	}
	addr, err := m.getReady(p, nil)
	return addr, err == nil
}

func (m *forwardManager) prepareCold(p peer.ID) (string, error) {
	ctx, cancel := context.WithTimeout(m.ctx, m.directWait)
	defer cancel()
	relayed, err := m.selectPath(ctx, p)
	if err != nil {
		return "", err
	}
	if !relayed {
		return m.getReady(p, nil)
	}
	relay := relayedConn(m.host, p)
	if relay == nil {
		return "", fmt.Errorf("selected relay activation path is no longer connected")
	}
	return m.getReady(p, relay)
}

func (m *forwardManager) bindRelayLocked(f *dynamicForward, relay network.Conn) {
	// Connected notifications run after the connection enters the swarm. Recheck here so a direct
	// connection that raced the relay selector cannot leave a relay binding behind after its
	// notification observed the entry one instruction earlier.
	if isDirectConn(relay) || (m.host != nil && directConn(m.host, f.peer) != nil) {
		if f.relayConnID != "" {
			f.relayConnID = ""
			f.relayGeneration++
		}
		return
	}
	if f.relayConnID != relay.ID() {
		f.relayGeneration++
	}
	f.relayConnID = relay.ID()
}

func (m *forwardManager) relayBindingLiveLocked(f *dynamicForward) bool {
	if f.relayConnID == "" {
		return false
	}
	for _, c := range m.host.Network().ConnsToPeer(f.peer) {
		if c.ID() == f.relayConnID && !isDirectConn(c) && !c.IsClosed() {
			return true
		}
	}
	f.relayConnID = ""
	f.relayGeneration++
	return false
}

func (m *forwardManager) invalidateRelay(f *dynamicForward, connID string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.entries[f.peer] == f && (connID == "" || f.relayConnID == connID) {
		f.relayConnID = ""
		f.relayGeneration++
	}
}

func (m *forwardManager) connected(c network.Conn) {
	if !isDirectConn(c) {
		return
	}
	m.mu.Lock()
	if f := m.entries[c.RemotePeer()]; f != nil && f.relayConnID != "" {
		f.relayConnID = ""
		f.relayGeneration++
	}
	m.mu.Unlock()
}

func (m *forwardManager) disconnected(c network.Conn) {
	if isDirectConn(c) {
		return
	}
	m.mu.Lock()
	if f := m.entries[c.RemotePeer()]; f != nil && f.relayConnID == c.ID() {
		f.relayConnID = ""
		f.relayGeneration++
	}
	m.mu.Unlock()
}

func (m *forwardManager) startDirectUpgrade(f *dynamicForward) {
	if m.host == nil || directConn(m.host, f.peer) != nil {
		return
	}
	m.mu.Lock()
	if m.closed || m.entries[f.peer] != f || f.relayConnID == "" || f.upgradeActive {
		m.mu.Unlock()
		return
	}
	f.upgradeActive = true
	m.upgradeWG.Add(1)
	m.mu.Unlock()

	go func() {
		defer m.upgradeWG.Done()
		defer func() {
			m.mu.Lock()
			f.upgradeActive = false
			m.mu.Unlock()
		}()
		for f.ctx.Err() == nil && directConn(m.host, f.peer) == nil {
			attemptCtx, cancel := context.WithTimeout(f.ctx, m.directWait)
			err := waitDirect(attemptCtx, m.host, f.peer, m.relays, m.policy)
			cancel()
			if err == nil {
				log.Printf("FORWARD %s: direct path upgraded in background", f.peer)
				return
			}
			timer := time.NewTimer(directDialRetryDelay)
			select {
			case <-f.ctx.Done():
				if !timer.Stop() {
					<-timer.C
				}
				return
			case <-timer.C:
			}
		}
	}()
}

func (f *dynamicForward) waitUntilAcceptable() {
	f.pauseMu.Lock()
	for f.acceptPaused {
		f.pauseCond.Wait()
	}
	f.pauseMu.Unlock()
}

// pauseAcceptAndLock interrupts a blocked Accept and returns holding acceptMu.
// An Accept that already returned keeps the lock until its connection is counted.
func (f *dynamicForward) pauseAcceptAndLock() {
	f.pauseMu.Lock()
	f.acceptPaused = true
	f.pauseMu.Unlock()
	_ = f.listener.SetDeadline(time.Now())
	f.acceptMu.Lock()
	_ = f.listener.SetDeadline(time.Time{})
}

func (f *dynamicForward) resumeAcceptAndUnlock() {
	f.pauseMu.Lock()
	f.acceptPaused = false
	f.pauseCond.Broadcast()
	f.pauseMu.Unlock()
	f.acceptMu.Unlock()
}

func (m *forwardManager) evictIdle() error {
	tried := make(map[*dynamicForward]bool)
	for {
		m.mu.Lock()
		var victim *dynamicForward
		for _, f := range m.entries {
			if !tried[f] && f.active == 0 && (victim == nil || f.lastUsed.Before(victim.lastUsed)) {
				victim = f
			}
		}
		m.mu.Unlock()
		if victim == nil {
			return fmt.Errorf("all %d forwards are busy", maxDynamicForwards)
		}

		victim.pauseAcceptAndLock()
		m.mu.Lock()
		current := m.entries[victim.peer] == victim
		idle := victim.active == 0
		if current && idle {
			delete(m.entries, victim.peer)
		}
		m.mu.Unlock()
		if current && idle {
			if m.host != nil {
				m.host.ConnManager().Unprotect(victim.peer, forwardProtectTag)
			}
			victim.cancel()
			_ = victim.listener.Close()
			victim.resumeAcceptAndUnlock()
			return nil
		}
		victim.resumeAcceptAndUnlock()
		tried[victim] = true
	}
}

func (m *forwardManager) accept(f *dynamicForward) {
	for {
		f.waitUntilAcceptable()
		f.acceptMu.Lock()
		f.pauseMu.Lock()
		paused := f.acceptPaused
		f.pauseMu.Unlock()
		if paused {
			f.acceptMu.Unlock()
			continue
		}
		c, err := f.listener.Accept()
		if err != nil {
			f.acceptMu.Unlock()
			if netErr, ok := err.(net.Error); ok && netErr.Timeout() {
				continue
			}
			return
		}
		m.mu.Lock()
		if m.entries[f.peer] != f {
			m.mu.Unlock()
			f.acceptMu.Unlock()
			_ = c.Close()
			continue
		}
		f.active++
		f.lastUsed = m.now()
		m.mu.Unlock()
		f.acceptMu.Unlock()
		go m.handle(f, c)
	}
}

func (m *forwardManager) handle(f *dynamicForward, c net.Conn) {
	defer func() {
		m.mu.Lock()
		f.active--
		f.lastUsed = m.now()
		m.mu.Unlock()
	}()
	s, err := m.openForwardStream(f)
	if err != nil {
		log.Printf("FORWARD %s: no direct activation path: %v", f.peer, err)
		_ = c.Close()
		return
	}
	if isDirectConn(s.Conn()) {
		log.Printf("FORWARD %s: DIRECT via %s (%s)", f.peer, s.Conn().RemoteMultiaddr(), directPathKind(s.Conn().RemoteMultiaddr()))
	} else {
		log.Printf("FORWARD %s: RELAYED via %s", f.peer, relayVia(s.Conn().RemoteMultiaddr()))
	}
	pipe(c, s)
}

func (m *forwardManager) openForwardStream(f *dynamicForward) (network.Stream, error) {
	var lastErr error
	for attempt := 0; attempt < 2; attempt++ {
		s, relayAttempt, relayID, err := m.openForwardStreamOnce(f)
		if err == nil {
			return s, nil
		}
		lastErr = err
		if relayAttempt {
			m.invalidateRelay(f, relayID)
		}
		if !relayAttempt || attempt == 1 {
			break
		}
	}
	return nil, lastErr
}

func (m *forwardManager) openForwardStreamOnce(f *dynamicForward) (network.Stream, bool, string, error) {
	if directConn(m.host, f.peer) != nil {
		ctx, cancel := context.WithTimeout(m.ctx, m.directWait)
		defer cancel()
		s, err := openDirectStream(ctx, m.host, f.peer, m.relays, m.policy, activationProto)
		return s, false, "", err
	}

	m.mu.Lock()
	current := m.entries[f.peer] == f
	relayReady := current && m.relayBindingLiveLocked(f)
	relayID := f.relayConnID
	m.mu.Unlock()
	if !current {
		return nil, false, "", fmt.Errorf("forward is closed")
	}
	if !relayReady {
		ctx, cancel := context.WithTimeout(m.ctx, m.directWait)
		relayed, err := m.selectPath(ctx, f.peer)
		cancel()
		if err != nil {
			return nil, false, "", err
		}
		if !relayed {
			ctx, cancel = context.WithTimeout(m.ctx, m.directWait)
			defer cancel()
			s, err := openDirectStream(ctx, m.host, f.peer, m.relays, m.policy, activationProto)
			return s, false, "", err
		}
		relay := relayedConn(m.host, f.peer)
		if relay == nil {
			return nil, true, "", fmt.Errorf("selected relay activation path is no longer connected")
		}
		m.mu.Lock()
		if m.entries[f.peer] == f {
			m.bindRelayLocked(f, relay)
			relayID = f.relayConnID
		}
		m.mu.Unlock()
	}

	m.startDirectUpgrade(f)
	ctx, cancel := context.WithTimeout(m.ctx, 30*time.Second)
	defer cancel()
	s, err := openActivationStream(ctx, f.peer, m.host.NewStream)
	if err != nil {
		return nil, true, relayID, err
	}
	if isDirectConn(s.Conn()) {
		m.invalidateRelay(f, "")
	} else {
		m.mu.Lock()
		if m.entries[f.peer] == f {
			m.bindRelayLocked(f, s.Conn())
		}
		m.mu.Unlock()
	}
	return s, true, relayID, nil
}

func (m *forwardManager) close() {
	m.cacheMu.Lock()
	defer m.cacheMu.Unlock()

	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	m.closed = true
	m.cancel()
	forwards := make([]*dynamicForward, 0, len(m.entries))
	for _, f := range m.entries {
		forwards = append(forwards, f)
	}
	m.mu.Unlock()
	for _, f := range forwards {
		f.pauseAcceptAndLock()
		m.mu.Lock()
		delete(m.entries, f.peer)
		m.mu.Unlock()
		if m.host != nil {
			m.host.ConnManager().Unprotect(f.peer, forwardProtectTag)
		}
		f.cancel()
		_ = f.listener.Close()
		f.resumeAcceptAndUnlock()
	}
	if m.host != nil && m.notifiee != nil {
		m.host.Network().StopNotify(m.notifiee)
	}
	m.upgradeWG.Wait()
	m.lifecycleWG.Wait()
}

func handleDialConn(h host.Host, c net.Conn, relays []peer.AddrInfo, directWait time.Duration, policy *outboundDialPolicy) {
	handleControlConn(h, c, relays, directWait, policy, nil, false)
}

func handleControlConn(h host.Host, c net.Conn, relays []peer.AddrInfo, directWait time.Duration, policy *outboundDialPolicy, forwards *forwardManager, allowRelay bool) {
	_ = c.SetReadDeadline(time.Now().Add(5 * time.Second))
	reader := bufio.NewReaderSize(c, maxDialLine+1)
	line, err := reader.ReadSlice('\n')
	if err == bufio.ErrBufferFull || len(line) > maxDialLine {
		writeDialError(c, fmt.Errorf("control line too long"))
		c.Close()
		return
	}
	if err != nil {
		writeDialError(c, fmt.Errorf("read control line: %w", err))
		c.Close()
		return
	}
	op, p, err := parseControlLine(line)
	if err != nil {
		writeDialError(c, err)
		c.Close()
		return
	}
	_ = c.SetDeadline(time.Time{})
	if op == "FORWARD" {
		if forwards == nil {
			writeDialError(c, fmt.Errorf("FORWARD unavailable"))
			_ = c.Close()
			return
		}
		addr, err := forwards.prepare(p)
		if err != nil {
			writeDialError(c, err)
			_ = c.Close()
			return
		}
		_, _ = fmt.Fprintf(c, "OK %s\n", addr)
		_ = c.Close()
		return
	}
	ctx, cancel := context.WithTimeout(context.Background(), directWait)
	defer cancel()
	s, err := openDirectNakdStream(ctx, h, p, relays, policy)
	if err != nil {
		writeDialError(c, err)
		c.Close()
		return
	}
	if _, err := io.WriteString(c, "OK direct\n"); err != nil {
		s.Reset()
		c.Close()
		return
	}
	log.Printf("DIAL %s: DIRECT via %s (%s)", p, s.Conn().RemoteMultiaddr(), directPathKind(s.Conn().RemoteMultiaddr()))
	pipe(c, s)
}

func serveDialListener(h host.Host, ln net.Listener, relays []peer.AddrInfo, directWait time.Duration, policy *outboundDialPolicy, allowRelay bool) {
	if allowRelay {
		log.Printf("dial listener on %s (direct wait %s; activation relay fallback enabled)", ln.Addr(), directWait)
	} else {
		log.Printf("dial listener on %s (direct wait %s)", ln.Addr(), directWait)
	}
	slots := make(chan struct{}, maxConcurrentDials)
	forwards := newForwardManager(h, relays, directWait, policy, allowRelay)
	defer forwards.close()
	for {
		c, err := ln.Accept()
		if err != nil {
			return
		}
		dispatchDialConn(c, slots, func(c net.Conn) {
			handleControlConn(h, c, relays, directWait, policy, forwards, allowRelay)
		})
	}
}

func dispatchDialConn(c net.Conn, slots chan struct{}, handle func(net.Conn)) {
	select {
	case slots <- struct{}{}:
		go func() {
			defer func() { <-slots }()
			handle(c)
		}()
	default:
		writeDialError(c, fmt.Errorf("busy"))
		_ = c.Close()
	}
}

// monitorConns logs each new connection and whether it's via a relay or DIRECT — so we
// can watch DCUtR upgrade a relay rendezvous into a direct hole-punched link.
func monitorConns(h host.Host) {
	seen := map[string]bool{}
	for {
		time.Sleep(5 * time.Second)
		for _, c := range h.Network().Conns() {
			a := c.RemoteMultiaddr().String()
			kind := "DIRECT"
			if strings.Contains(a, "p2p-circuit") {
				kind = "RELAY"
			}
			key := c.RemotePeer().String() + "|" + a
			if !seen[key] {
				seen[key] = true
				log.Printf("CONN %s via %s [%s]", c.RemotePeer(), a, kind)
			}
		}
	}
}

// pipe copies bytes bidirectionally between two streams until either side closes.
func pipe(a, b io.ReadWriteCloser) {
	done := make(chan struct{}, 2)
	cp := func(dst io.Writer, src io.Reader) { io.Copy(dst, src); done <- struct{}{} }
	go cp(a, b)
	go cp(b, a)
	<-done
	a.Close()
	b.Close()
}

// runForward listens on a local TCP addr; each accepted connection is carried to the
// peer over a fresh libp2p stream — so the engine dials localhost and reaches the peer.
func runForward(h host.Host, listenAddr, peerMaddr string, relays []peer.AddrInfo,
	policy *outboundDialPolicy, directWait time.Duration, allowRelayed bool) {
	// pre-establish the connection so DCUtR can upgrade relay->direct BEFORE data flows
	// (otherwise the engine's first stream lands on the slow relay connection).
	if ma, err := multiaddr.NewMultiaddr(peerMaddr); err == nil {
		if ai, err := peer.AddrInfoFromP2pAddr(ma); err == nil {
			ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
			if err := h.Connect(ctx, *ai); err != nil {
				log.Printf("forward pre-connect %s: %v", ai.ID, err)
			}
			cancel()
		}
	}
	ln, err := net.Listen("tcp", listenAddr)
	if err != nil {
		log.Fatalf("forward listen %s: %v", listenAddr, err)
	}
	log.Printf("forward %s -> %s", listenAddr, peerMaddr)
	serveForwardListener(h, ln, peerMaddr, relays, policy, directWait, allowRelayed)
}

func serveForwardListener(h host.Host, ln net.Listener, peerMaddr string, relays []peer.AddrInfo,
	policy *outboundDialPolicy, directWait time.Duration, allowRelayed bool) {
	for {
		c, err := ln.Accept()
		if err != nil {
			log.Printf("forward accept: %v", err)
			return
		}
		go func() {
			s, err := openStream(h, peerMaddr, relays, policy, directWait, allowRelayed)
			if err != nil {
				log.Printf("forward dial: %v", err)
				c.Close()
				return
			}
			pipe(c, s)
		}()
	}
}

// runInbound pipes each inbound libp2p stream to a fresh connection to the local
// engine — so the engine accepts on localhost, fed by its ring neighbours.
func runInbound(h host.Host, engineAddr string) {
	runInboundWithPolicy(h, engineAddr, false, false)
}

func runInboundWithPolicy(h host.Host, engineAddr string, requireDirect, allowRelayed bool) {
	runInboundGated(h, engineAddr, requireDirect, allowRelayed, nil)
}

// runInboundGated is runInboundWithPolicy plus an optional caller allowlist (-inbound-allow-file). The remote PeerId is
// the Noise-authenticated identity of the connection, so a listed key is a proof, not a claim. nil = no caller gate.
func runInboundGated(h host.Host, engineAddr string, requireDirect, allowRelayed bool, callers *relayAllowlist) {
	h.SetStreamHandler(activationProto, func(s network.Stream) {
		if callers != nil && !callers.contains(s.Conn().RemotePeer()) {
			log.Printf("refused inbound tunnel stream from %s: not on -inbound-allow-file", s.Conn().RemotePeer())
			_ = s.Reset()
			return
		}
		if !activationPathAllowed(requireDirect, allowRelayed, s.Conn().Stat().Limited, s.Conn().RemoteMultiaddr().String()) {
			log.Printf("refused inbound activation stream over limited/relayed connection from %s", s.Conn().RemotePeer())
			_ = s.Reset()
			return
		}
		c, err := net.Dial("tcp", engineAddr)
		if err != nil {
			log.Printf("inbound -> engine %s: %v", engineAddr, err)
			s.Reset()
			return
		}
		pipe(s, c)
	})
}

// runNakdInbound is deliberately separate from the activation tunnel. Legacy activation streams can
// still opt into relay circuits, while nakd already has its own relay fallback; carrying its bytes over
// a limited circuit would waste the rendezvous relay's tight data allowance.
func runNakdInbound(h host.Host, nakdAddr string) {
	h.SetStreamHandler(nakdProto, func(s network.Stream) {
		if !isDirectConn(s.Conn()) {
			log.Printf("refused inbound nakd stream over limited/relayed connection from %s", s.Conn().RemotePeer())
			_ = s.Reset()
			return
		}
		c, err := net.Dial("tcp", nakdAddr)
		if err != nil {
			log.Printf("inbound -> nakd %s: %v", nakdAddr, err)
			s.Reset()
			return
		}
		pipe(s, c)
	})
}
