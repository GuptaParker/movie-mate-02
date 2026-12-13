const STORAGE_KEY = "moviemate_profile_v1";
const TOKEN_KEY = "moviemate_token_v1";

const state = {
  meta: null,
  activeTab: "hybrid",
  hybridSource: "personal", // 'personal' | 'dataset'
  datasetUserId: 0,
  hybridNetflix: false,
  systemMode: "trending",
  systemNetflix: false,
  systemOffset: 0,
  systemTotal: 0,
  activeMood: "none",
  authMode: "login",
  token: null,
  user: null,
  movieCache: {},
  profile: {
    ratings: {},       // { catalog_id: number }
    likedIds: [],      // [ catalog_id ]
    genres: [],        // [ "Sci-Fi", ... ]
    keywords: "",
    savedMovies: {},   // { catalog_id: minimal movie obj }
  },
};

let kwTimer = null;
let syncTimer = null;

function loadProfile() {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw);
      state.profile = {
        ratings: parsed.ratings || {},
        likedIds: parsed.likedIds || [],
        genres: parsed.genres || [],
        keywords: parsed.keywords || "",
        savedMovies: parsed.savedMovies || {},
      };
    }
  } catch (e) {
    console.warn("Could not load saved profile:", e);
  }
}

function saveProfile() {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(state.profile));
  } catch (e) {
    console.warn("Could not persist profile:", e);
  }
  updateProfileIndicators();
  renderUserNav();
  scheduleServerSync();
}

function scheduleServerSync() {
  if (!state.token) return;
  clearTimeout(syncTimer);
  syncTimer = setTimeout(async () => {
    try {
      await fetch("/api/auth/profile", {
        method: "PUT",
        headers: {
          "Content-Type": "application/json",
          Authorization: `Bearer ${state.token}`,
        },
        body: JSON.stringify(state.profile),
      });
    } catch (e) {
      console.warn("Profile sync failed:", e);
    }
  }, 250);
}

function showToast(msg) {
  const el = document.getElementById("toast");
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(el._t);
  el._t = setTimeout(() => el.classList.remove("show"), 2600);
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function updateProfileIndicators() {
  const rCount = Object.keys(state.profile.ratings).length;
  const gCount = state.profile.genres.length;
  const lCount = state.profile.likedIds.length;
  document.getElementById("profileBadge").textContent = rCount + lCount;
  const kwNote = state.profile.keywords.trim() ? ", keywords active" : "";
  document.getElementById("personalSignalSummary").textContent =
    `${rCount} rated, ${lCount} watchlist, ${gCount} genres${kwNote}`;
}

function switchTab(tab) {
  state.activeTab = tab;
  document.querySelectorAll(".nav-tab").forEach((b) => {
    b.classList.toggle("active", b.dataset.tab === tab);
  });
  document.querySelectorAll(".view-section").forEach((s) => {
    s.classList.toggle("active", s.id === `tab-${tab}`);
  });
  if (tab === "hybrid") loadHybridRecommendations();
  if (tab === "system" && document.getElementById("systemGrid").children.length === 0) {
    loadSystemBrowse(true);
  }
  if (tab === "profile") renderProfileStudio();
}

function setHybridSource(src) {
  state.hybridSource = src;
  document.getElementById("modeMyProfileBtn").classList.toggle("active", src === "personal");
  document.getElementById("modeDatasetBtn").classList.toggle("active", src === "dataset");
  document.getElementById("personalStatusBox").style.display = src === "personal" ? "block" : "none";
  document.getElementById("datasetUserBox").style.display = src === "dataset" ? "flex" : "none";
  document.getElementById("datasetUserHistoryPanel").style.display = src === "dataset" ? "block" : "none";
  if (src === "dataset") {
    loadDatasetUserProfile(state.datasetUserId);
  }
  loadHybridRecommendations();
}

function onDatasetUserChange() {
  state.datasetUserId = parseInt(document.getElementById("datasetUserSelect").value, 10) || 0;
  loadDatasetUserProfile(state.datasetUserId);
  loadHybridRecommendations();
}

const MOOD_PRESETS = {
  none: { genres: [], keywords: [] },
  scifi: { genres: ["Science Fiction"], keywords: ["space", "future", "mind-bending", "cyberpunk"] },
  thriller: { genres: ["Thriller", "Mystery", "Crime"], keywords: ["twist", "detective", "suspense"] },
  action: { genres: ["Action", "Adventure"], keywords: ["heist", "mission", "fast-paced"] },
  comedy: { genres: ["Comedy"], keywords: ["witty", "feel-good", "hilarious"] },
  drama: { genres: ["Drama"], keywords: ["masterpiece", "character", "oscar"] },
};

function setQuickMood(mood, btn) {
  state.activeMood = mood;
  document.querySelectorAll(".mood-pill").forEach((b) => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  loadHybridRecommendations();
}

function onWeightSlide() {
  const cf = parseInt(document.getElementById("sliderCf").value, 10);
  const cb = parseInt(document.getElementById("sliderCb").value, 10);
  const sys = parseInt(document.getElementById("sliderSys").value, 10);
  const sum = cf + cb + sys || 1;
  const pCf = Math.round((cf / sum) * 100);
  const pCb = Math.round((cb / sum) * 100);
  const pSys = Math.max(0, 100 - pCf - pCb);
  document.getElementById("valCf").textContent = `${pCf}%`;
  document.getElementById("valCb").textContent = `${pCb}%`;
  document.getElementById("valSys").textContent = `${pSys}%`;
  const fCf = document.getElementById("fusionCf");
  const fCb = document.getElementById("fusionCb");
  const fSys = document.getElementById("fusionSys");
  if (fCf && fCb && fSys) {
    fCf.style.width = `${pCf}%`;
    fCb.style.width = `${pCb}%`;
    fSys.style.width = `${pSys}%`;
  }
}

function applyWeightPreset(cf, cb, sys) {
  document.getElementById("sliderCf").value = cf;
  document.getElementById("sliderCb").value = cb;
  document.getElementById("sliderSys").value = sys;
  onWeightSlide();
  loadHybridRecommendations();
}

function setSystemPlatform(platform, btn) {
  const sel = document.getElementById("systemPlatformFilter");
  if (sel) sel.value = platform;
  document.querySelectorAll("#systemPlatformPills .pill-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.plat === platform);
  });
  loadSystemBrowse(true);
}

function setSystemMode(mode, btn) {
  state.systemMode = mode;
  document.querySelectorAll("[data-sysmode]").forEach((b) => b.classList.remove("active"));
  if (btn) btn.classList.add("active");
  loadSystemBrowse(true);
}

function rateMovie(catalogId, stars) {
  const cid = String(catalogId);
  if (state.profile.ratings[cid] === stars) {
    delete state.profile.ratings[cid];
    showToast("Removed rating");
  } else {
    state.profile.ratings[cid] = stars;
    if (state.movieCache[catalogId]) {
      state.profile.savedMovies[cid] = state.movieCache[catalogId];
    }
    showToast(`Rated ${stars}★ — personal interest updated`);
  }
  saveProfile();
  refreshVisibleRatings();
  if (state.activeTab === "hybrid" && state.hybridSource === "personal") {
    loadHybridRecommendations();
  } else if (state.activeTab === "profile") {
    renderRatedGrid();
  }
}

function toggleLikeMovie(catalogId) {
  const idx = state.profile.likedIds.indexOf(catalogId);
  if (idx >= 0) {
    state.profile.likedIds.splice(idx, 1);
    showToast("Removed from watchlist");
  } else {
    state.profile.likedIds.push(catalogId);
    if (state.movieCache[catalogId]) {
      state.profile.savedMovies[String(catalogId)] = state.movieCache[catalogId];
    }
    showToast("Saved to watchlist — added to personal interest");
  }
  saveProfile();
  refreshVisibleRatings();
  if (state.activeTab === "hybrid" && state.hybridSource === "personal") {
    loadHybridRecommendations();
  } else if (state.activeTab === "profile") {
    renderRatedGrid();
  }
}

function refreshVisibleRatings() {
  document.querySelectorAll(".movie-card[data-cid]").forEach((card) => {
    const cid = parseInt(card.dataset.cid, 10);
    const curRating = state.profile.ratings[String(cid)] || 0;
    const isLiked = state.profile.likedIds.includes(cid);
    card.querySelectorAll(".star-btn").forEach((btn, i) => {
      btn.classList.toggle("filled", i + 1 <= curRating);
    });
    const wb = card.querySelector(".watch-btn");
    if (wb) {
      wb.classList.toggle("liked", isLiked);
      wb.textContent = isLiked ? "♥ Saved" : "♡ Save";
    }
  });
}

function buildFallbackHtml(m) {
  return `
    <div class="poster-fallback">
      <div class="poster-fallback-meta">${esc(m.genres.slice(0, 2).join(" • ") || m.source)}</div>
      <div>
        <div class="poster-fallback-title">${esc(m.title)}</div>
        <div class="poster-fallback-meta" style="margin-top:0.3rem;">${m.year || ""} ${m.director ? "• " + esc(m.director) : ""}</div>
      </div>
    </div>
  `;
}

function handlePosterError(imgEl, catalogId) {
  const m = state.movieCache[catalogId];
  if (m) {
    imgEl.outerHTML = buildFallbackHtml(m);
  }
}

function renderPosterHtml(m) {
  if (!m.poster_url) return buildFallbackHtml(m);
  return `<img src="${esc(m.poster_url)}" alt="${esc(m.title)}" loading="lazy" onerror="handlePosterError(this, ${m.catalog_id})" />`;
}

const PLATFORM_CLASS = {
  "Netflix": "plat-netflix",
  "Prime Video": "plat-prime",
  "Disney+": "plat-disney",
  "HBO Max": "plat-hbo",
  "Apple TV+": "plat-apple",
  "Hulu": "plat-hulu",
};

const PLATFORM_SHORT = {
  "Netflix": "NETFLIX",
  "Prime Video": "PRIME",
  "Disney+": "DISNEY+",
  "HBO Max": "HBO MAX",
  "Apple TV+": "APPLE TV+",
  "Hulu": "HULU",
};

function renderPlatformBadges(platforms, maxCount = 2) {
  const list = Array.isArray(platforms) ? platforms.slice(0, maxCount) : [];
  if (!list.length) return "";
  return `<div class="platform-badge-group">${list
    .map((p) => `<span class="plat-badge ${PLATFORM_CLASS[p] || "plat-prime"}">${esc(PLATFORM_SHORT[p] || p)}</span>`)
    .join("")}</div>`;
}

function createMovieCard(m, showHybridBreakdown = false) {
  state.movieCache[m.catalog_id] = m;
  const curRating = state.profile.ratings[String(m.catalog_id)] || 0;
  const isLiked = state.profile.likedIds.includes(m.catalog_id);

  let topBadge = `<span class="match-badge">★ ${m.weighted_rating}</span>`;
  if (showHybridBreakdown && m.hybrid_score !== undefined) {
    topBadge = `<span class="match-badge">${Math.round(m.hybrid_score)}% Match · ${m.predicted_rating}★</span>`;
  } else if (m.match_score !== undefined) {
    topBadge = `<span class="match-badge">${Math.round(m.match_score)}% Similar</span>`;
  }

  const platformBadges = renderPlatformBadges(m.platforms || (m.on_netflix ? ["Netflix"] : []), 2);

  let breakdownHtml = "";
  if (showHybridBreakdown && m.hybrid_score !== undefined) {
    const cf = m.cf_score || 0;
    const cb = m.cb_score || 0;
    const sys = m.sys_score || 0;
    const tot = cf + cb + sys || 1;
    breakdownHtml = `
      <div class="score-breakdown">
        <div class="tri-bar" title="CF ${cf}% | Content ${cb}% | System ${sys}%">
          <div class="tri-cf" style="width:${(cf / tot) * 100}%"></div>
          <div class="tri-cb" style="width:${(cb / tot) * 100}%"></div>
          <div class="tri-sys" style="width:${(sys / tot) * 100}%"></div>
        </div>
        <div class="score-labels mono">
          <span style="color:var(--cf-color)">CF ${Math.round(cf)}%</span>
          <span style="color:var(--cb-color)">CB ${Math.round(cb)}%</span>
          <span style="color:var(--sys-color)">SYS ${Math.round(sys)}%</span>
        </div>
        <div class="reason-text">${esc(m.reason || "")}</div>
      </div>
    `;
  }

  const starsHtml = [1, 2, 3, 4, 5]
    .map(
      (s) =>
        `<button class="star-btn ${s <= curRating ? "filled" : ""}" onclick="event.stopPropagation(); rateMovie(${m.catalog_id}, ${s})" title="Rate ${s} stars">★</button>`
    )
    .join("");

  return `
    <article class="movie-card" data-cid="${m.catalog_id}">
      <div class="poster-wrap" onclick="openMovieModal(${m.catalog_id})">
        ${renderPosterHtml(m)}
        <div class="card-badges">
          ${topBadge}
          ${platformBadges}
        </div>
      </div>
      <div class="card-body">
        <div class="card-title" onclick="openMovieModal(${m.catalog_id})">${esc(m.title)}</div>
        <div class="card-meta">
          <span>${m.year || "N/A"}${m.director ? " · " + esc(m.director) : ""}</span>
          <span class="mono">TMDB ${m.vote_average}</span>
        </div>
        <div class="genre-chips">
          ${m.genres.slice(0, 3).map((g) => `<span class="chip">${esc(g)}</span>`).join("")}
        </div>
        ${breakdownHtml}
        <div class="star-bar">
          <div class="stars">${starsHtml}</div>
          <button class="watch-btn ${isLiked ? "liked" : ""}" onclick="event.stopPropagation(); toggleLikeMovie(${m.catalog_id})">
            ${isLiked ? "♥ Saved" : "♡ Save"}
          </button>
        </div>
      </div>
    </article>
  `;
}

async function loadHybridRecommendations() {
  const cf = parseInt(document.getElementById("sliderCf").value, 10) / 100;
  const cb = parseInt(document.getElementById("sliderCb").value, 10) / 100;
  const sys = parseInt(document.getElementById("sliderSys").value, 10) / 100;
  const genre = document.getElementById("hybridGenreFilter").value;
  const platform = document.getElementById("hybridPlatformFilter").value;
  const yearVal = document.getElementById("hybridYearFilter").value;

  const keywords = state.profile.keywords
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const moodCfg = MOOD_PRESETS[state.activeMood] || MOOD_PRESETS.none;
  const baseGenres = state.hybridSource === "personal" ? state.profile.genres : [];
  const mergedGenres = [...new Set([...baseGenres, ...moodCfg.genres])];
  const mergedKeywords = [...new Set([...(state.hybridSource === "personal" ? keywords : []), ...moodCfg.keywords])];

  const payload = {
    dataset_user_id: state.hybridSource === "dataset" ? state.datasetUserId : null,
    user_ratings: state.hybridSource === "personal" ? state.profile.ratings : {},
    preferred_genres: mergedGenres,
    preferred_keywords: mergedKeywords,
    liked_ids: state.hybridSource === "personal" ? state.profile.likedIds : [],
    w_cf: cf,
    w_cb: cb,
    w_sys: sys,
    genre_filter: genre === "All" ? null : genre,
    platform_filter: platform === "All" ? null : platform,
    year_min: yearVal ? parseInt(yearVal, 10) : null,
    limit: 25,
  };

  const res = await fetch("/api/recommend/hybrid", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();

  document.getElementById("hybridModeBadge").textContent = data.mode;
  const ew = data.effective_weights || { cf: 0, cb: 0, sys: 1 };
  document.getElementById("effectiveWeightsLabel").textContent =
    `Active: CF ${Math.round(ew.cf * 100)}% · CB ${Math.round(ew.cb * 100)}% · SYS ${Math.round(ew.sys * 100)}%`;

  document.getElementById("hybridResultCount").textContent = `${data.items.length} ranked recommendations`;
  const heroEl = document.getElementById("hybridHero");
  const grid = document.getElementById("hybridGrid");
  if (!data.items.length) {
    heroEl.innerHTML = "";
    grid.innerHTML = `<div class="empty-state">No movies match these filters. Try relaxing the genre or era filter.</div>`;
    return;
  }
  const [spotlight, ...rest] = data.items;
  renderHeroSpotlight(spotlight);
  grid.innerHTML = (rest.length ? rest : data.items).map((m) => createMovieCard(m, true)).join("");
  attachSpatialTilt();
}

function renderHeroSpotlight(m) {
  state.movieCache[m.catalog_id] = m;
  const heroEl = document.getElementById("hybridHero");
  const pct = Math.round(m.hybrid_score || m.system_score || 85);
  const r = 40;
  const circ = 2 * Math.PI * r;
  const offset = circ - (Math.min(Math.max(pct, 0), 100) / 100) * circ;
  const isLiked = state.profile.likedIds.includes(m.catalog_id);
  const bgStyle = m.poster_url ? `background-image: url('${esc(m.poster_url)}')` : "";

  heroEl.innerHTML = `
    <div class="hero-spotlight">
      <div class="hero-backdrop-blur" style="${bgStyle}"></div>
      <div class="hero-poster" onclick="openMovieModal(${m.catalog_id})">
        ${renderPosterHtml(m)}
      </div>
      <div>
        <div class="hero-eyebrow">★ #1 Spatial Hybrid Spotlight · ${m.predicted_rating ?? m.weighted_rating}★ Predicted</div>
        <h2 class="hero-title" onclick="openMovieModal(${m.catalog_id})">${esc(m.title)} ${m.year ? `(${m.year})` : ""}</h2>
        <div class="genre-chips" style="margin-bottom:0.65rem;">
          ${m.genres.slice(0, 4).map((g) => `<span class="chip">${esc(g)}</span>`).join("")}
          ${m.director ? `<span class="chip">Dir: ${esc(m.director)}</span>` : ""}
          ${m.runtime ? `<span class="chip mono">${m.runtime}m</span>` : ""}
          ${renderPlatformBadges(m.platforms || (m.on_netflix ? ["Netflix"] : []), 4)}
        </div>
        <p class="hero-overview">${esc(m.overview || m.tagline || "Top personalized match based on collaborative, content, and system signals.")}</p>
        <div style="font-size:0.78rem; color:var(--text-muted); margin-bottom:0.85rem;">
          <strong style="color:#fff;">Why it fits:</strong> ${esc(m.reason || "High hybrid confidence")}
        </div>
        <div class="btn-group">
          <button class="primary-btn" onclick="openMovieModal(${m.catalog_id})">Explore &amp; Similar Movies</button>
          <button class="secondary-btn" onclick="rateMovie(${m.catalog_id}, 5)">★ Rate 5 Stars</button>
          <button class="secondary-btn" onclick="toggleLikeMovie(${m.catalog_id})">${isLiked ? "♥ Saved" : "♡ Save to Watchlist"}</button>
        </div>
      </div>
      <div class="hero-ring-box">
        <div class="match-ring">
          <svg viewBox="0 0 96 96">
            <circle cx="48" cy="48" r="${r}" stroke="rgba(255,255,255,0.12)" stroke-width="7" fill="none"/>
            <circle cx="48" cy="48" r="${r}" stroke="#fbbf24" stroke-width="7" fill="none"
              stroke-linecap="round" stroke-dasharray="${circ.toFixed(1)}" stroke-dashoffset="${offset.toFixed(1)}"/>
          </svg>
          <div class="match-ring-text">
            <div class="match-ring-pct">${pct}%</div>
            <div class="match-ring-sub">Match</div>
          </div>
        </div>
        <div class="score-labels mono" style="gap:0.55rem; margin-top:0.65rem; font-size:0.72rem;">
          <span style="color:var(--cf-color)">CF ${Math.round(m.cf_score || 0)}%</span>
          <span style="color:var(--cb-color)">CB ${Math.round(m.cb_score || 0)}%</span>
          <span style="color:var(--sys-color)">SYS ${Math.round(m.sys_score || 0)}%</span>
        </div>
      </div>
    </div>
  `;
}

async function loadDatasetUserProfile(uid) {
  const res = await fetch(`/api/users/${uid}`);
  if (!res.ok) return;
  const data = await res.json();
  document.getElementById("datasetUserTitle").textContent = `Dataset User #${data.user_id} Taste History`;
  document.getElementById("datasetUserMeta").textContent =
    `${data.total_ratings} ratings in Dataset.csv · Average rating ${data.avg_rating}★`;
  document.getElementById("datasetUserGenres").innerHTML = data.top_genres
    .map((g) => `<span class="chip">${esc(g.genre)} (${g.count})</span>`)
    .join("");
  document.getElementById("datasetUserRatedChips").innerHTML = data.rated_movies
    .map(
      (m) =>
        `<button class="pill-btn" onclick="openMovieModal(${m.catalog_id})">${esc(m.title)} · ${m.user_rating}★</button>`
    )
    .join("");
}

async function loadSystemBrowse(reset = true) {
  if (reset) state.systemOffset = 0;
  const q = document.getElementById("systemSearchInput").value.trim();
  const genre = document.getElementById("systemGenreFilter").value;
  const platform = document.getElementById("systemPlatformFilter").value;
  document.querySelectorAll("#systemPlatformPills .pill-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.plat === platform);
  });
  const params = new URLSearchParams({
    mode: state.systemMode,
    limit: "24",
    offset: String(state.systemOffset),
  });
  if (genre && genre !== "All") params.set("genre", genre);
  if (platform && platform !== "All") params.set("platform", platform);
  if (q) params.set("query", q);

  const res = await fetch(`/api/system/browse?${params.toString()}`);
  const data = await res.json();
  state.systemTotal = data.total;

  const grid = document.getElementById("systemGrid");
  if (reset) {
    grid.innerHTML = data.items.length
      ? data.items.map((m) => createMovieCard(m, false)).join("")
      : `<div class="empty-state">No movies found matching "${esc(q)}".</div>`;
  } else {
    grid.insertAdjacentHTML("beforeend", data.items.map((m) => createMovieCard(m, false)).join(""));
  }
  state.systemOffset += data.items.length;
  attachSpatialTilt();
  document.getElementById("systemResultCount").textContent =
    `Showing ${Math.min(state.systemOffset, data.total)} of ${data.total.toLocaleString()} movies`;
  document.getElementById("loadMoreSystemBtn").style.display =
    state.systemOffset < data.total ? "inline-block" : "none";
}

function toggleGenrePref(genre) {
  const idx = state.profile.genres.indexOf(genre);
  if (idx >= 0) state.profile.genres.splice(idx, 1);
  else state.profile.genres.push(genre);
  saveProfile();
  renderProfileStudio();
}

function saveKeywordsDebounced() {
  clearTimeout(kwTimer);
  kwTimer = setTimeout(() => {
    state.profile.keywords = document.getElementById("profileKeywordsInput").value;
    saveProfile();
  }, 250);
}

function clearPersonalProfile() {
  state.profile = { ratings: {}, likedIds: [], genres: [], keywords: "", savedMovies: {} };
  saveProfile();
  renderProfileStudio();
  showToast("Personal profile cleared");
}

function renderRatedGrid() {
  const ratedIds = new Set([
    ...Object.keys(state.profile.ratings).map(Number),
    ...state.profile.likedIds,
  ]);
  const movies = [...ratedIds]
    .map((id) => state.movieCache[id] || state.profile.savedMovies[String(id)])
    .filter(Boolean);
  const el = document.getElementById("myRatedGrid");
  if (!movies.length) {
    el.innerHTML = `<div class="empty-state">You haven't rated or saved any movies yet. Rate a few movies below to activate personalized predictions!</div>`;
  } else {
    el.innerHTML = movies.map((m) => createMovieCard(m, false)).join("");
    attachSpatialTilt();
  }
}

async function renderProfileStudio() {
  const genres = (state.meta?.genres || []).filter((g) => g !== "All").slice(0, 22);
  document.getElementById("profileGenresPicker").innerHTML = genres
    .map(
      (g) =>
        `<button class="pill-btn cb ${state.profile.genres.includes(g) ? "active" : ""}" onclick="toggleGenrePref('${esc(g)}')">${esc(g)}</button>`
    )
    .join("");
  document.getElementById("profileKeywordsInput").value = state.profile.keywords;
  renderRatedGrid();

  const calGrid = document.getElementById("calibrationGrid");
  if (!calGrid.children.length) {
    const res = await fetch("/api/system/browse?mode=top_rated&limit=12");
    const data = await res.json();
    calGrid.innerHTML = data.items.map((m) => createMovieCard(m, false)).join("");
    attachSpatialTilt();
  }
}

async function openMovieModal(catalogId) {
  const res = await fetch(`/api/movies/${catalogId}`);
  if (!res.ok) return;
  const m = await res.json();
  state.movieCache[m.catalog_id] = m;

  const curRating = state.profile.ratings[String(m.catalog_id)] || 0;
  const isLiked = state.profile.likedIds.includes(m.catalog_id);
  const starsHtml = [1, 2, 3, 4, 5]
    .map(
      (s) =>
        `<button class="star-btn ${s <= curRating ? "filled" : ""}" style="font-size:1.35rem" onclick="rateMovie(${m.catalog_id}, ${s}); openMovieModal(${m.catalog_id})">★</button>`
    )
    .join("");

  document.getElementById("modalContent").innerHTML = `
    <div class="modal-hero">
      <div class="poster-wrap" style="border-radius:12px; cursor:default;">
        ${renderPosterHtml(m)}
      </div>
      <div>
        <div style="display:flex; gap:0.5rem; flex-wrap:wrap; margin-bottom:0.5rem;">
          <span class="chip mono">${esc(m.source)}</span>
          ${renderPlatformBadges(m.platforms || (m.on_netflix ? ["Netflix"] : []), 4)}
          ${m.in_cf ? `<span class="chip" style="color:var(--cf-color)">In SVD CF Matrix</span>` : ""}
        </div>
        <h2 style="font-size:1.55rem; line-height:1.2;">${esc(m.title)} ${m.year ? `(${m.year})` : ""}</h2>
        ${m.tagline ? `<p style="color:var(--amber); font-style:italic; margin-top:0.25rem;">"${esc(m.tagline)}"</p>` : ""}
        <div class="genre-chips" style="margin:0.75rem 0;">
          ${m.genres.map((g) => `<span class="chip">${esc(g)}</span>`).join("")}
          ${m.runtime ? `<span class="chip mono">${m.runtime} min</span>` : ""}
          ${m.country ? `<span class="chip">${esc(m.country)}</span>` : ""}
        </div>
        <p style="color:var(--text-muted); font-size:0.92rem; margin-bottom:0.9rem;">${esc(m.overview || "No overview available.")}</p>
        <div style="font-size:0.86rem; color:var(--text-muted); display:grid; gap:0.3rem; margin-bottom:1rem;">
          ${m.director ? `<div><strong>Director:</strong> <button class="pill-btn" style="padding:0.15rem 0.5rem;" onclick="searchFromModal('${esc(m.director)}')">${esc(m.director)}</button></div>` : ""}
          ${m.cast.length ? `<div><strong>Cast:</strong> ${m.cast.map((c) => `<button class="pill-btn" style="padding:0.15rem 0.5rem; margin:0.1rem;" onclick="searchFromModal('${esc(c)}')">${esc(c)}</button>`).join("")}</div>` : ""}
          <div><strong>System Quality:</strong> Bayesian ${m.weighted_rating}★ · TMDB ${m.vote_average} (${m.vote_count.toLocaleString()} votes) · System Score ${m.system_score}%</div>
        </div>
        <div style="display:flex; align-items:center; gap:1rem; flex-wrap:wrap; padding:0.75rem; background:var(--bg-card); border-radius:10px; border:1px solid var(--border);">
          <div>
            <div style="font-size:0.72rem; color:var(--text-muted); text-transform:uppercase;">Your Rating</div>
            <div class="stars">${starsHtml}</div>
          </div>
          <button class="watch-btn ${isLiked ? "liked" : ""}" style="padding:0.45rem 0.85rem; font-size:0.85rem;" onclick="toggleLikeMovie(${m.catalog_id}); openMovieModal(${m.catalog_id})">
            ${isLiked ? "♥ In Watchlist" : "♡ Add to Watchlist"}
          </button>
        </div>
      </div>
    </div>
    <div>
      <h3 style="font-size:1rem; margin-bottom:0.3rem;">More Like This (Item-Item Hybrid Similarity)</h3>
      <p style="font-size:0.8rem; color:var(--text-muted);">Blends TF-IDF content similarity and Collaborative Filtering latent space neighbors.</p>
      <div class="similar-strip">
        ${m.similar.map((s) => createMovieCard(s, false)).join("")}
      </div>
    </div>
  `;
  document.getElementById("movieModal").classList.add("open");
  attachSpatialTilt();
}

function searchFromModal(person) {
  closeModal();
  switchTab("system");
  document.getElementById("systemSearchInput").value = person;
  loadSystemBrowse(true);
}

function closeModal() {
  document.getElementById("movieModal").classList.remove("open");
}

function renderAnalytics() {
  const st = state.meta.stats;
  const kpis = [
    { val: st.total_catalog_movies.toLocaleString(), label: "Unified Catalog Movies" },
    { val: st.total_ratings.toLocaleString(), label: "User-Movie Ratings Linked" },
    { val: st.collaborative_users.toLocaleString(), label: "Collaborative Filtering Users" },
    { val: st.netflix_movies.toLocaleString(), label: "Netflix Movies Integrated" },
    { val: `${st.avg_rating}★`, label: "Global Mean Rating (μ)" },
    { val: `${st.bayesian_C}★`, label: `Bayesian Prior (m=${st.bayesian_m})` },
  ];
  document.getElementById("analyticsKpis").innerHTML = kpis
    .map(
      (k) => `
      <div class="kpi-card">
        <div class="kpi-val">${k.val}</div>
        <div class="kpi-label">${k.label}</div>
      </div>`
    )
    .join("");

  const evalMap = st.eval_metrics || {};
  const rows = [
    { key: "system", label: "System Basis (Bayesian Quality + Pop)" },
    { key: "content", label: "Content-Based Filtering (TF-IDF kNN)" },
    { key: "collaborative", label: "Collaborative Filtering (SVD 40 Factors)" },
    { key: "hybrid", label: "Hybrid Model (CF + Content + System)", highlight: true },
  ];
  document.querySelector("#evalTable tbody").innerHTML = rows
    .map((r) => {
      const m = evalMap[r.key] || {};
      return `
        <tr class="${r.highlight ? "highlight-row" : ""}">
          <td><strong>${r.label}</strong></td>
          <td class="mono">${m.rmse ?? "-"}</td>
          <td class="mono">${m.mae ?? "-"}</td>
          <td class="mono">${m.precision_at_10 ?? "-"}</td>
          <td class="mono">${m.recall_at_10 ?? "-"}</td>
          <td class="mono">${m.ndcg_at_10 ?? "-"}</td>
        </tr>
      `;
    })
    .join("");

  const topGenres = Object.entries(st.top_genres || {});
  const maxCount = topGenres.length ? topGenres[0][1] : 1;
  document.getElementById("genreBars").innerHTML = topGenres
    .map(
      ([g, c]) => `
      <div>
        <div style="display:flex; justify-content:space-between; font-size:0.8rem; margin-bottom:0.2rem;">
          <span>${esc(g)}</span>
          <span class="mono" style="color:var(--text-muted)">${c.toLocaleString()}</span>
        </div>
        <div class="bar-track"><div class="bar-fill" style="width:${(c / maxCount) * 100}%"></div></div>
      </div>`
    )
    .join("");
}

function attachSpatialTilt() {
  document.querySelectorAll(".movie-card").forEach((card) => {
    if (card.dataset.tiltBound) return;
    card.dataset.tiltBound = "1";
    card.addEventListener("mousemove", (e) => {
      const rect = card.getBoundingClientRect();
      const px = (e.clientX - rect.left) / rect.width;
      const py = (e.clientY - rect.top) / rect.height;
      const rx = (0.5 - py) * 10;
      const ry = (px - 0.5) * 12;
      card.style.setProperty("--rx", `${rx.toFixed(2)}deg`);
      card.style.setProperty("--ry", `${ry.toFixed(2)}deg`);
      card.style.setProperty("--mx", `${(px * 100).toFixed(1)}%`);
      card.style.setProperty("--my", `${(py * 100).toFixed(1)}%`);
    });
    card.addEventListener("mouseleave", () => {
      card.style.setProperty("--rx", "0deg");
      card.style.setProperty("--ry", "0deg");
    });
  });
}

function renderUserNav() {
  const slot = document.getElementById("userNavSlot");
  if (!slot) return;
  if (!state.user) {
    slot.innerHTML = `
      <button class="user-pill-btn" onclick="openAuthModal('login')">
        <span class="user-avatar-mini">👤</span>
        <span>Sign In</span>
      </button>
    `;
    return;
  }
  const u = state.user;
  const initials = (u.display_name || u.username || "U")
    .split(/\s+/)
    .map((p) => p[0])
    .join("")
    .slice(0, 2)
    .toUpperCase();
  const rCount = Object.keys(state.profile.ratings).length;
  slot.innerHTML = `
    <button class="user-pill-btn" onclick="toggleUserDropdown(event)">
      <span class="user-avatar-mini" style="background:${esc(u.avatar_color || '#fbbf24')}">${esc(initials)}</span>
      <span>${esc(u.display_name)}</span>
      <span style="font-size:0.7rem; opacity:0.7;">▾</span>
    </button>
    <div class="user-dropdown" id="userDropdown">
      <div class="user-dd-header">
        <div style="font-weight:700; font-size:0.9rem;">${esc(u.display_name)}</div>
        <div class="mono" style="font-size:0.74rem; color:var(--text-muted);">@${esc(u.username)} · ${rCount} ratings</div>
      </div>
      <button class="user-dd-item" onclick="closeUserDropdown(); setHybridSource('personal'); switchTab('hybrid')">⚡ My Hybrid Feed</button>
      <button class="user-dd-item" onclick="closeUserDropdown(); switchTab('profile')">❤️ My Taste Studio</button>
      <button class="user-dd-item" onclick="closeUserDropdown(); switchTab('system')">🎬 System Discovery</button>
      <button class="user-dd-item" onclick="closeUserDropdown(); openAuthModal('login')">🔄 Switch Account</button>
      <button class="user-dd-item danger" onclick="logoutUser()">⎋ Sign Out</button>
    </div>
  `;
}

function toggleUserDropdown(e) {
  e.stopPropagation();
  const dd = document.getElementById("userDropdown");
  if (dd) dd.classList.toggle("open");
}

function closeUserDropdown() {
  const dd = document.getElementById("userDropdown");
  if (dd) dd.classList.remove("open");
}

function openAuthModal(mode = "login") {
  setAuthMode(mode);
  document.getElementById("authError").style.display = "none";
  document.getElementById("authModal").classList.add("open");
}

function closeAuthModal() {
  document.getElementById("authModal").classList.remove("open");
}

function setAuthMode(mode) {
  state.authMode = mode;
  document.getElementById("authTabLogin").classList.toggle("active", mode === "login");
  document.getElementById("authTabRegister").classList.toggle("active", mode === "register");
  document.getElementById("authDisplayNameRow").style.display = mode === "register" ? "block" : "none";
  document.getElementById("authModalTitle").textContent =
    mode === "register" ? "Create Movie Mate Account" : "Sign In to Movie Mate";
  document.getElementById("authSubmitBtn").textContent =
    mode === "register" ? "Create Account & Continue" : "Sign In";
  document.getElementById("authError").style.display = "none";
}

function applyAuthenticatedSession(token, user) {
  state.token = token;
  state.user = user;
  localStorage.setItem(TOKEN_KEY, token);

  const srv = user.profile || {};
  const hasServerData =
    Object.keys(srv.ratings || {}).length > 0 ||
    (srv.likedIds || []).length > 0 ||
    (srv.genres || []).length > 0 ||
    Boolean((srv.keywords || "").trim());

  if (hasServerData) {
    state.profile = {
      ratings: srv.ratings || {},
      likedIds: srv.likedIds || [],
      genres: srv.genres || [],
      keywords: srv.keywords || "",
      savedMovies: srv.savedMovies || {},
    };
  }
  localStorage.setItem(STORAGE_KEY, JSON.stringify(state.profile));
  if (!hasServerData) {
    scheduleServerSync();
  }
  updateProfileIndicators();
  renderUserNav();
  if (state.activeTab === "profile") renderProfileStudio();
  if (state.activeTab === "hybrid") loadHybridRecommendations();
}

async function submitAuthForm(e) {
  e.preventDefault();
  const errEl = document.getElementById("authError");
  errEl.style.display = "none";

  const username = document.getElementById("authUsername").value.trim();
  const displayName = document.getElementById("authDisplayName").value.trim();
  const password = document.getElementById("authPassword").value;

  const url = state.authMode === "register" ? "/api/auth/register" : "/api/auth/login";
  const body =
    state.authMode === "register"
      ? { username, display_name: displayName, password }
      : { username, password };

  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  if (!res.ok) {
    errEl.textContent = data.detail || "Authentication failed.";
    errEl.style.display = "block";
    return;
  }

  applyAuthenticatedSession(data.token, data.user);
  closeAuthModal();
  showToast(`Welcome to Movie Mate, ${data.user.display_name}!`);
}

async function loginDemoAccount() {
  document.getElementById("authUsername").value = "demo";
  document.getElementById("authPassword").value = "demo123";
  setAuthMode("login");
  await submitAuthForm({ preventDefault() {} });
}

async function logoutUser() {
  closeUserDropdown();
  if (state.token) {
    try {
      await fetch("/api/auth/logout", {
        method: "POST",
        headers: { Authorization: `Bearer ${state.token}` },
      });
    } catch (_) {}
  }
  state.token = null;
  state.user = null;
  localStorage.removeItem(TOKEN_KEY);
  renderUserNav();
  showToast("Signed out of Movie Mate");
}

async function restoreAuthSession() {
  const savedToken = localStorage.getItem(TOKEN_KEY);
  if (!savedToken) {
    renderUserNav();
    return;
  }
  try {
    const res = await fetch("/api/auth/me", {
      headers: { Authorization: `Bearer ${savedToken}` },
    });
    if (res.ok) {
      const data = await res.json();
      applyAuthenticatedSession(savedToken, data.user);
      return;
    }
  } catch (_) {}
  localStorage.removeItem(TOKEN_KEY);
  renderUserNav();
}

async function init() {
  document.addEventListener("click", closeUserDropdown);
  loadProfile();
  updateProfileIndicators();
  await restoreAuthSession();

  const res = await fetch("/api/meta");
  state.meta = await res.json();

  const genreOpts = state.meta.genres
    .map((g) => `<option value="${esc(g)}">${esc(g)}</option>`)
    .join("");
  document.getElementById("hybridGenreFilter").innerHTML = genreOpts;
  document.getElementById("systemGenreFilter").innerHTML = genreOpts;

  const platOpts = (state.meta.platforms || ["All", "Netflix", "Prime Video", "Disney+", "HBO Max", "Apple TV+", "Hulu"])
    .map((p) => `<option value="${esc(p)}">${p === "All" ? "All Platforms" : esc(p)}</option>`)
    .join("");
  document.getElementById("hybridPlatformFilter").innerHTML = platOpts;
  document.getElementById("systemPlatformFilter").innerHTML = platOpts;

  const userSel = document.getElementById("datasetUserSelect");
  const sampleOpts = state.meta.sample_users
    .map((u) => `<option value="${u.user_id}">User #${u.user_id} (${u.ratings_count} ratings)</option>`)
    .join("");
  // Also allow picking any user from 0..943
  let extraOpts = "";
  for (let i = 0; i <= Math.min(state.meta.max_user_id, 100); i++) {
    if (!state.meta.sample_users.some((s) => s.user_id === i)) {
      extraOpts += `<option value="${i}">User #${i}</option>`;
    }
  }
  userSel.innerHTML = `<optgroup label="Featured Users">${sampleOpts}</optgroup><optgroup label="More Dataset Users">${extraOpts}</optgroup>`;

  onWeightSlide();
  await loadHybridRecommendations();
}

init();
