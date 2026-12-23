package main

import (
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"log"
	"net"
	"net/http"
	"os"
	"strings"
	"sync"
	"time"
)

const (
	authCookieName       = "vllm_manager_session"
	sessionTTL           = 24 * time.Hour
	loginRateLimitWindow = time.Minute
	loginRateLimitMax    = 5
)

type dashboardAuth struct {
	password string
	mu       sync.Mutex
	sessions map[string]time.Time   // token -> expiry
	loginAt  map[string][]time.Time // client IP -> failed attempt times
}

func newDashboardAuth() *dashboardAuth {
	password := strings.TrimSpace(os.Getenv("VLLM_MANAGER_PASSWORD"))
	if password == "" {
		return &dashboardAuth{}
	}
	return &dashboardAuth{
		password: password,
		sessions: make(map[string]time.Time),
		loginAt:  make(map[string][]time.Time),
	}
}

func randomSessionToken() string {
	var data [32]byte
	if _, err := rand.Read(data[:]); err != nil {
		log.Fatalf("failed to initialize dashboard auth session: %v", err)
	}
	return hex.EncodeToString(data[:])
}

func (a *dashboardAuth) required() bool {
	return a != nil && a.password != ""
}

func clientIP(r *http.Request) string {
	host, _, err := net.SplitHostPort(strings.TrimSpace(r.RemoteAddr))
	if err != nil {
		return strings.TrimSpace(r.RemoteAddr)
	}
	return host
}

// checkLogin applies the rate limit, compares the password and records a
// failure under one lock, so parallel requests cannot all pass the limit.
func (a *dashboardAuth) checkLogin(ip string, password string) (ok bool, limited bool) {
	a.mu.Lock()
	defer a.mu.Unlock()
	now := time.Now()
	a.pruneLocked(now)
	cutoff := now.Add(-loginRateLimitWindow)
	recent := 0
	for _, at := range a.loginAt[ip] {
		if at.After(cutoff) {
			recent++
		}
	}
	if recent >= loginRateLimitMax {
		return false, true
	}
	if subtle.ConstantTimeCompare([]byte(password), []byte(a.password)) != 1 {
		a.loginAt[ip] = append(a.loginAt[ip], now)
		return false, false
	}
	return true, false
}

func (a *dashboardAuth) lookupSession(token string) bool {
	if token == "" {
		return false
	}
	a.mu.Lock()
	defer a.mu.Unlock()
	expiresAt, ok := a.sessions[token]
	if !ok {
		return false
	}
	if time.Now().After(expiresAt) {
		delete(a.sessions, token)
		return false
	}
	return true
}

func (a *dashboardAuth) createSession() (string, time.Time) {
	token := randomSessionToken()
	now := time.Now()
	expiresAt := now.Add(sessionTTL)
	a.mu.Lock()
	a.pruneLocked(now)
	a.sessions[token] = expiresAt
	a.mu.Unlock()
	return token, expiresAt
}

// pruneLocked drops expired sessions and IPs with no recent failed login, so
// neither map grows for the life of the process. Runs on each login.
func (a *dashboardAuth) pruneLocked(now time.Time) {
	for token, expiresAt := range a.sessions {
		if now.After(expiresAt) {
			delete(a.sessions, token)
		}
	}
	cutoff := now.Add(-loginRateLimitWindow)
	for ip, attempts := range a.loginAt {
		if len(attempts) == 0 || !attempts[len(attempts)-1].After(cutoff) {
			delete(a.loginAt, ip)
		}
	}
}

func (a *dashboardAuth) deleteSession(token string) {
	if token == "" {
		return
	}
	a.mu.Lock()
	delete(a.sessions, token)
	a.mu.Unlock()
}

func (a *dashboardAuth) authenticated(r *http.Request) bool {
	if !a.required() {
		return true
	}
	cookie, err := r.Cookie(authCookieName)
	if err != nil {
		return false
	}
	return a.lookupSession(cookie.Value)
}

func (a *dashboardAuth) require(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		if !a.authenticated(r) {
			writeJSONError(w, http.StatusUnauthorized, "authentication required")
			return
		}
		next(w, r)
	}
}

func (a *dashboardAuth) statusHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	writeJSON(w, map[string]bool{
		"required":      a.required(),
		"authenticated": a.authenticated(r),
	})
}

func (a *dashboardAuth) loginHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if !a.required() {
		writeJSON(w, map[string]bool{"required": false, "authenticated": true})
		return
	}

	var req struct {
		Password string `json:"password"`
	}
	if !decodeJSONBody(w, r, &req) {
		return
	}
	ok, limited := a.checkLogin(clientIP(r), req.Password)
	if limited {
		writeJSONError(w, http.StatusTooManyRequests, "too many login attempts")
		return
	}
	if !ok {
		writeJSONError(w, http.StatusUnauthorized, "Invalid Password")
		return
	}

	if cookie, err := r.Cookie(authCookieName); err == nil {
		a.deleteSession(cookie.Value)
	}
	token, _ := a.createSession()
	http.SetCookie(w, &http.Cookie{
		Name:     authCookieName,
		Value:    token,
		Path:     "/",
		HttpOnly: true,
		SameSite: http.SameSiteLaxMode,
		Secure:   r.TLS != nil,
		MaxAge:   int(sessionTTL.Seconds()),
	})
	writeJSON(w, map[string]bool{"required": true, "authenticated": true})
}

func (a *dashboardAuth) logoutHandler(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		writeJSONError(w, http.StatusMethodNotAllowed, "method not allowed")
		return
	}
	if cookie, err := r.Cookie(authCookieName); err == nil {
		a.deleteSession(cookie.Value)
	}
	http.SetCookie(w, &http.Cookie{
		Name:     authCookieName,
		Value:    "",
		Path:     "/",
		HttpOnly: true,
		SameSite: http.SameSiteLaxMode,
		Secure:   r.TLS != nil,
		MaxAge:   -1,
	})
	writeJSON(w, map[string]bool{"authenticated": false})
}
