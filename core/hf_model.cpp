/* hf_model.cpp -- resolve a --model that is a Hugging Face repo id (hf_model.h).
 *
 * main.cpp calls resolve_hf_model() once, between config_parse and the Engine; bring-up then sees
 * a plain file or directory. Fetching is scripts/hfget.sh (curl and jq), run as a child process
 * from libexec/radiance/ beside the binary, installed or in the build tree.
 *
 * Downloads go to the XDG cache by default, or --download-dir (vLLM's name), not $RADIANCE_HOME,
 * which is a plugin search path whose default is not user-writable.
 *
 * An unreachable hub does not stop a restart: hfget.sh exits 3 when it changed nothing on disk,
 * and the copy a complete fetch left (marked by its success manifest) is served with a warning.
 * Any other failure may leave a partial file, so nothing is served. */
#include "hf_model.h"

#include "rad_internal.h"

#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#if defined(_WIN32)
#include <fstream>
#include "os/os.h"   /* Brilliance: exe_dir, spawn_and_wait, local_app_data -- the Windows fetcher */
#endif

namespace rad {

namespace fs = std::filesystem;

namespace {

bool repo_part(const std::string& p) {
    if (p.empty() || p.front() == '.' || p.front() == '-') return false;
    for (char ch : p) {
        const bool ok = (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
                        (ch >= '0' && ch <= '9') || ch == '.' || ch == '_' || ch == '-';
        if (!ok) return false;
    }
    return true;
}

#if !defined(_WIN32)   /* Brilliance: no fork or /bin/sh on Windows; see resolve_hf_model */
constexpr const char* kHfgetCommand = "hfget.sh";
/* <exe>/../libexec/radiance/hfget.sh, which is where the install puts it and where the build
 * copies it. */
std::string hfget_path() {
    char buf[4096];
    const ssize_t n = readlink("/proc/self/exe", buf, sizeof buf - 1);
    if (n <= 0) return std::string();
    buf[n] = '\0';
    const fs::path p = fs::path(buf).parent_path() / ".." / "libexec" / "radiance" / "hfget.sh";
    std::error_code ec;
    return fs::is_regular_file(p, ec) ? p.lexically_normal().string() : std::string();
}

/* The script's exit status, or -1 when it could not be run. `rev` empty leaves the script's own
 * default: the repo's moving default branch. */
int run_hfget(const std::string& script, const std::string& repo, const std::string& dest,
              const std::string& rev) {
    const pid_t pid = fork();
    if (pid < 0) {
        RAD_ERR("hfget: fork: %s", std::strerror(errno));
        return -1;
    }
    if (pid == 0) {
        const char* argv[] = { "sh", script.c_str(), repo.c_str(), dest.c_str(),
                               rev.empty() ? nullptr : rev.c_str(), nullptr };
        execv("/bin/sh", const_cast<char* const*>(argv));
        static constexpr char kMsg[] = "hfget: execv /bin/sh failed\n";
        const ssize_t ignored = ::write(STDERR_FILENO, kMsg, sizeof(kMsg) - 1);
        (void)ignored;
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
#else
constexpr const char* kHfgetCommand = "manage.py hfget";
/* Brilliance: keep Python and the manager in the same package as the running binary, including
 * a version reached through current\. Never search PATH, the working directory or a parent install. */
struct Hfget {
    std::string python, manager;
    bool empty() const { return python.empty(); }
};

Hfget hfget_path() {
    const fs::path dir(os::widen(os::exe_dir()));
    if (!dir.is_absolute()) return {};
    const bool supervisor = _wcsicmp(dir.filename().c_str(), L"brt") == 0 &&
                            _wcsicmp(dir.parent_path().filename().c_str(), L"runtime") == 0;
    const fs::path root = supervisor ? dir.parent_path().parent_path() : dir.parent_path();
    fs::path python = root / "runtime/python/python.exe";
    fs::path manager = root / "engine/manage.py";
    std::error_code ec;
    // Only an uninstalled build has this CMake locator. A partial package must fail closed.
    if (!supervisor && !fs::exists(root / "runtime", ec) && !ec && !fs::exists(root / "engine", ec) && !ec &&
        fs::is_regular_file(root / "CMakeCache.txt", ec)) {
        std::ifstream locator(root / "CMakeFiles/brilliance-source.txt");
        std::string source;
        if (!std::getline(locator, source)) return {};
        const fs::path checkout(os::widen(source));
        if (!checkout.is_absolute()) return {};
        python = checkout / ".toolchain/python/python.exe";
        manager = checkout / "win/engine/manage.py";
    }
    if (!fs::is_regular_file(python, ec) || !fs::is_regular_file(manager, ec)) return {};
    return {os::narrow(python.make_preferred().native()), os::narrow(manager.make_preferred().native())};
}

/* The script's exit status, or -1 when it could not be run; started in a job that dies with this
 * process (os::spawn_and_wait), so a server stopped mid-fetch leaves no child writing the cache.
 * `resolved`, when given, receives the folder hfget used (its -ResolvedTo): a repository its owner
 * renamed is one model under both names (win/libexec/repo-aliases.json), and a copy already held under
 * the old name's folder is served there rather than fetched again into the one `dest` names. */
int run_hfget(const Hfget& script, const std::string& repo, const std::string& dest,
              const std::string& rev, std::string* resolved = nullptr) {
    std::string cmd = os::quote_arg(script.python) + " -I -B " + os::quote_arg(script.manager) +
                      " hfget " + os::quote_arg(repo) + " " + os::quote_arg(dest);
    if (!rev.empty()) cmd += " " + os::quote_arg(rev);
    std::string note;
    if (resolved) {
        static std::atomic<int> seq{0};
        note = os::temp_dir() + "\\brl-hfget-" + std::to_string((long long)getpid()) + "-" +
               std::to_string(++seq) + ".txt";
        cmd += " -ResolvedTo " + os::quote_arg(note);
    }
    const long long rc = os::spawn_and_wait(cmd);
    if (rc < 0) RAD_ERR("hfget: could not start %s: %s", script.python.c_str(), std::strerror(errno));
    if (resolved) {
        resolved->clear();
        if (FILE* f = std::fopen(note.c_str(), "rb")) {
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) resolved->append(buf, n);
            std::fclose(f);
        }
        std::remove(note.c_str());
        while (!resolved->empty() && (resolved->back() == '\r' || resolved->back() == '\n' || resolved->back() == ' '))
            resolved->pop_back();
    }
    return rc < 0 || rc > 255 ? -1 : (int)rc;
}
#endif  /* !_WIN32 */

#if !defined(_WIN32)   /* Brilliance: hf_default_download_dir's Windows branch asks neither */
/* Nearest existing ancestor is writable and traversable by the effective user. Used to detect
 * unwritable $HOME values such as HOME=/ in non-root containers before hfget.sh fails with EACCES. */
bool path_creatable_or_writable(const fs::path& p) {
    std::error_code ec;
    fs::path cur = p;
    while (!cur.empty()) {
        if (fs::exists(cur, ec))
            return ::access(cur.c_str(), W_OK | X_OK) == 0;
        const fs::path parent = cur.parent_path();
        if (parent == cur) break;
        cur = parent;
    }
    return false;
}
#endif  /* !_WIN32 */

std::string join_subpath(const char* base, const char* sub) {
    std::string b(base);
    while (b.size() > 1 && b.back() == '/') b.pop_back();
    if (b == "/") return std::string(sub);
    return b + sub;
}

#if !defined(_WIN32)
bool safe_private_dir_or_creatable(const std::string& root, const std::string& leaf) {
    auto check_existing = [](const std::string& p) -> int {
        struct stat st{};
        if (::lstat(p.c_str(), &st) != 0) return errno == ENOENT ? 0 : -1;
        if (!S_ISDIR(st.st_mode)) return -1;
        if (st.st_uid != ::geteuid() || (st.st_mode & (S_IWGRP | S_IWOTH)) != 0) return -1;
        return ::access(p.c_str(), W_OK | X_OK) == 0 ? 1 : -1;
    };
    const int r = check_existing(root);
    if (r < 0) return false;
    if (r == 0) {
        if (::mkdir(root.c_str(), 0700) != 0 && errno != EEXIST) return false;
        if (check_existing(root) <= 0) return false;
    }
    const int l = check_existing(leaf);
    if (l < 0) return false;
    return true;
}
#endif

}  /* namespace */

bool hf_repo_id(const std::string& s) {
    std::error_code ec;
    if (s.empty() || fs::exists(s, ec)) return false;
    const size_t slash = s.find('/');
    if (slash == std::string::npos || s.find('/', slash + 1) != std::string::npos) return false;
    const std::string owner = s.substr(0, slash), name = s.substr(slash + 1);
    if (!repo_part(owner) || !repo_part(name)) return false;
    for (const char* suf : { ".rad", ".safetensors", ".gguf", ".json" })
        if (name.ends_with(suf)) return false;
    return true;
}

std::string hf_default_download_dir() {
#if defined(_WIN32)
    /* Brilliance: BRILLIANCE_HF_CACHE names the store a Windows machine keeps its models in (its
     * operator's, as Brilliance 0.2.2 read it); then XDG_CACHE_HOME as upstream reads it; then
     * %LOCALAPPDATA%\radiance\hf, Windows' per-user cache, where Linux would use ~/.cache. */
    if (const char* b = std::getenv("BRILLIANCE_HF_CACHE"); b && *b) return std::string(b);
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x) return join_subpath(x, "/radiance/hf");
    if (const std::string l = os::local_app_data(); !l.empty()) return l + "/radiance/hf";
    return std::string();
#else
    if (const char* x = std::getenv("XDG_CACHE_HOME"); x && *x)
        return join_subpath(x, "/radiance/hf");
    if (const char* h = std::getenv("HOME"); h && *h) {
        const std::string dir = join_subpath(h, "/.cache/radiance/hf");
        if (path_creatable_or_writable(dir)) return dir;
        const char* tmp = std::getenv("TMPDIR");
        const char* base = (tmp && *tmp) ? tmp : "/tmp";
        const std::string uid_root =
            join_subpath(base, ("/radiance-" + std::to_string((unsigned long)::geteuid())).c_str());
        const std::string fallback = uid_root + "/hf";
        if (safe_private_dir_or_creatable(uid_root, fallback)) return fallback;
        return dir;
    }
    return std::string();
#endif
}

std::string hf_served_path(const std::string& dir, std::string* why) {
    std::vector<std::string> rad;
    int64_t other_fmt = 0;
    std::error_code ec;
    for (const fs::directory_entry& e : fs::directory_iterator(dir, ec)) {
        std::error_code fe;
        if (!e.is_regular_file(fe)) continue;
        const std::string name = e.path().filename().string();
        if (name.ends_with(".rad")) rad.push_back(name);
        /* A repo fetched with hfget holds its source weights beside anything the operator or a
         * conversion added later; a container sitting among them is not self-appointing. */
        else if (name.ends_with(".safetensors") || name.ends_with(".gguf")) ++other_fmt;
    }
    if (ec) {
        if (why) *why = dir + ": " + ec.message();
        return std::string();
    }
    if (rad.empty()) return dir;
    if (rad.size() == 1) {
        if (other_fmt > 0) {
            if (why)
                *why = dir + " holds the container " + rad[0] + " beside safetensors or gguf weights; " +
                       "pass the one to serve as --model " + dir + "/<file>";
            return std::string();
        }
        return dir + "/" + rad[0];
    }
    std::string names;
    for (size_t i = 0; i < rad.size(); ++i) names += (i ? ", " : "") + rad[i];
    if (why)
        *why = dir + " holds " + std::to_string(rad.size()) + " containers (" + names +
               "); pass the one to serve as --model " + dir + "/<file>";
    return std::string();
}

bool resolve_hf_model(Config& c) {
    if (!hf_repo_id(c.model)) return true;
    const std::string repo = c.model;
    /* Brilliance: one process of a process-per-card job fetches. Ranks fetching into one folder at
     * once meet in its files, and a rank that finds one in use ends the job. */
    if (c.ppc_model) {
        const std::string path = *c.ppc_model;
        c.ppc_model.reset();
        if (path.empty()) {
            RAD_ERR("--model %s: it could not be fetched before the ranks started (above)", repo.c_str());
            return false;
        }
        c.model = path;
        RAD_INFO("model: serving %s", c.model.c_str());
        return true;
    }
    if (c.ppc_rank > 0) {
        RAD_ERR("--model %s: rank %d of a process-per-card job does not fetch a repository, and it was "
                "not told where the fetched copy is", repo.c_str(), c.ppc_rank);
        return false;
    }
    const std::string root = c.download_dir.empty() ? hf_default_download_dir() : c.download_dir;
    if (root.empty()) {
        RAD_ERR("--model %s: no download directory -- neither XDG_CACHE_HOME nor HOME is set; "
                "name one with --download-dir", repo.c_str());
        return false;
    }
    std::string dest = root + "/" + repo;
    std::error_code ec;
    bool cached = fs::is_regular_file(dest + "/.hfget-manifest", ec);

    const auto script = hfget_path();
    if (script.empty()) {
        if (!cached) {
#if defined(_WIN32)
            /* Brilliance: Windows' fetcher and where it is (hfget_path). */
            RAD_ERR("--model %s: not a path here, and the Hugging Face fetcher is incomplete "
                    "(need private Python and engine\\manage.py)", repo.c_str());
#else
            RAD_ERR("--model %s: not a path here, and hfget.sh, which fetches a Hugging Face repo, is "
                    "not installed beside this binary (libexec/radiance/)", repo.c_str());
#endif
            return false;
        }
        RAD_WARN("model: the fetcher is not installed beside this binary; serving cached copy of %s",
                 repo.c_str());
    } else {
        RAD_INFO("model: %s is not a path here; fetching it as a Hugging Face repo into %s",
                 repo.c_str(), dest.c_str());
#if defined(_WIN32)
        /* Brilliance: hfget says which folder it used (a renamed repository, run_hfget); that folder
         * is served, and its own manifest says whether a copy there is complete. */
        std::string used;
        const int rc = run_hfget(script, repo, dest, c.model_revision, &used);
        if (!used.empty() && fs::path(used).lexically_normal() != fs::path(dest).lexically_normal()) {
            std::error_code uec;
            cached = fs::is_regular_file(used + "/.hfget-manifest", uec);
            dest = used;
        }
#else
        const int rc = run_hfget(script, repo, dest, c.model_revision);
#endif
        if (rc != 0) {
            if (rc == 3 && cached) {
                RAD_WARN("model: %s could not be checked for changes (%s, above); serving the "
                         "copy fetched before", repo.c_str(), kHfgetCommand);
            } else {
                RAD_ERR("--model %s: not a path here, and fetching it as a Hugging Face repo failed "
                        "(%s exit %d, above)", repo.c_str(), kHfgetCommand, rc);
                return false;
            }
        }
    }
    std::string why;
    const std::string path = hf_served_path(dest, &why);
    if (path.empty()) {
        RAD_ERR("--model %s: %s", repo.c_str(), why.c_str());
        return false;
    }
    c.model = path;
    RAD_INFO("model: serving %s", c.model.c_str());
    return true;
}

std::string hf_vectors_cache_dir(const Config& c) {
    const std::string root = c.download_dir.empty() ? hf_default_download_dir() : c.download_dir;
    if (root.empty()) return std::string();
    return root + "/" + kHfVectorsRepo;
}

bool hf_fetch_vectors(const Config& c, std::string* out_dir) {
    if (out_dir) out_dir->clear();
    const std::string dest = hf_vectors_cache_dir(c);
    if (dest.empty()) {
        RAD_WARN("control vectors: no download cache directory (set --download-dir, XDG_CACHE_HOME, "
                 "or HOME) to fetch %s", kHfVectorsRepo);
        return false;
    }
    std::error_code ec;
    const bool cached = fs::is_regular_file(dest + "/.hfget-manifest", ec);
    /* Brilliance: a follower rank takes what the leader fetched (resolve_hf_model). */
    if (c.ppc_rank > 0) {
        if (cached && out_dir) *out_dir = dest;
        return cached;
    }
    const auto script = hfget_path();
    if (script.empty()) {
        if (cached) {
            if (out_dir) *out_dir = dest;
            return true;
        }
#if defined(_WIN32)
        RAD_WARN("control vectors: private Python or engine\\manage.py is missing, "
                 "so %s could not be fetched", kHfVectorsRepo);
#else
        RAD_WARN("control vectors: hfget.sh is not installed beside this binary (libexec/radiance/), "
                 "so %s could not be fetched", kHfVectorsRepo);
#endif
        return false;
    }
    RAD_INFO("control vectors: fetching %s into %s", kHfVectorsRepo, dest.c_str());
    const int rc = run_hfget(script, kHfVectorsRepo, dest, std::string());
    if (rc != 0) {
        if (rc == 3 && cached) {
            RAD_WARN("control vectors: %s could not be checked for updates (%s, above); "
                     "using cached copy in %s", kHfVectorsRepo, kHfgetCommand, dest.c_str());
        } else {
            RAD_WARN("control vectors: fetching %s failed (%s exit %d)", kHfVectorsRepo, kHfgetCommand, rc);
            return false;
        }
    }
    if (out_dir) *out_dir = dest;
    return true;
}

}  /* namespace rad */
