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
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#if defined(_WIN32)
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
        std::fprintf(stderr, "hfget: /bin/sh: %s\n", std::strerror(errno));
        _exit(127);
    }
    int status = 0;
    while (waitpid(pid, &status, 0) < 0)
        if (errno != EINTR) return -1;
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}
#else
/* Brilliance: the Windows fetcher, win/libexec/hfget.ps1, which the build and the install put in
 * <exe>\..\libexec\brilliance\. It is hfget.sh's twin, exit code for exit code, on the curl.exe and
 * PowerShell Windows ships. The process-per-card supervisor of the package is in runtime\brt, one
 * folder deeper than bin. */
std::string hfget_path() {
    for (const char* up : { "..", "../.." }) {
        const fs::path p = fs::path(os::exe_dir()) / up / "libexec" / "brilliance" / "hfget.ps1";
        std::error_code ec;
        if (fs::is_regular_file(p, ec)) return p.lexically_normal().string();
    }
    return std::string();
}

/* The script's exit status, or -1 when it could not be run; started in a job that dies with this
 * process (os::spawn_and_wait), so a server stopped mid-fetch leaves no curl writing the cache.
 * `resolved`, when given, receives the folder hfget.ps1 used (its -ResolvedTo): a repository its owner
 * renamed is one model under both names (win/libexec/repo-aliases.json), and a copy already held under
 * the old name's folder is served there rather than fetched again into the one `dest` names. */
int run_hfget(const std::string& script, const std::string& repo, const std::string& dest,
              const std::string& rev, std::string* resolved = nullptr) {
    const std::string ps = os::system_dir() + "\\WindowsPowerShell\\v1.0\\powershell.exe";
    std::string cmd = "\"" + ps + "\" -NoProfile -NonInteractive -ExecutionPolicy Bypass -File \"" +
                      script + "\" \"" + repo + "\" \"" + dest + "\"";
    if (!rev.empty()) cmd += " \"" + rev + "\"";
    std::string note;
    if (resolved) {
        static std::atomic<int> seq{0};
        note = os::temp_dir() + "\\brl-hfget-" + std::to_string((long long)getpid()) + "-" +
               std::to_string(++seq) + ".txt";
        cmd += " -ResolvedTo \"" + note + "\"";
    }
    const long long rc = os::spawn_and_wait(cmd);
    if (rc < 0) RAD_ERR("hfget: could not start %s: %s", ps.c_str(), std::strerror(errno));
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
        const std::string fallback = join_subpath(base, "/radiance/hf");
        if (path_creatable_or_writable(fallback)) return fallback;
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
        *why = dir + ": " + ec.message();
        return std::string();
    }
    if (rad.empty()) return dir;
    if (rad.size() == 1) {
        if (other_fmt > 0) {
            *why = dir + " holds the container " + rad[0] + " beside safetensors or gguf weights; " +
                   "pass the one to serve as --model " + dir + "/<file>";
            return std::string();
        }
        return dir + "/" + rad[0];
    }
    std::string names;
    for (size_t i = 0; i < rad.size(); ++i) names += (i ? ", " : "") + rad[i];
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

    const std::string script = hfget_path();
    if (script.empty()) {
#if defined(_WIN32)
        /* Brilliance: Windows' fetcher and where it is (hfget_path). */
        RAD_ERR("--model %s: not a path here, and hfget.ps1, which fetches a Hugging Face repo, "
                "is not installed beside this binary (libexec\\brilliance\\)", repo.c_str());
#else
        RAD_ERR("--model %s: not a path here, and hfget.sh, which fetches a Hugging Face repo, is "
                "not installed beside this binary (libexec/radiance/)", repo.c_str());
#endif
        return false;
    }
    RAD_INFO("model: %s is not a path here; fetching it as a Hugging Face repo into %s",
             repo.c_str(), dest.c_str());
#if defined(_WIN32)
    /* Brilliance: hfget.ps1 says which folder it used (a renamed repository, run_hfget); that folder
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
            RAD_WARN("model: %s could not be checked for changes (hfget.sh, above); serving the "
                     "copy fetched before", repo.c_str());
        } else {
            RAD_ERR("--model %s: not a path here, and fetching it as a Hugging Face repo failed "
                    "(hfget.sh exit %d, above)", repo.c_str(), rc);
            return false;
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
    const std::string script = hfget_path();
    if (script.empty()) {
        if (cached) {
            if (out_dir) *out_dir = dest;
            return true;
        }
        RAD_WARN("control vectors: hfget.sh is not installed beside this binary (libexec/radiance/), "
                 "so %s could not be fetched", kHfVectorsRepo);
        return false;
    }
    RAD_INFO("control vectors: fetching %s into %s", kHfVectorsRepo, dest.c_str());
    const int rc = run_hfget(script, kHfVectorsRepo, dest, std::string());
    if (rc != 0) {
        if (rc == 3 && cached) {
            RAD_WARN("control vectors: %s could not be checked for updates (hfget.sh, above); "
                     "using cached copy in %s", kHfVectorsRepo, dest.c_str());
        } else {
            RAD_WARN("control vectors: fetching %s failed (hfget.sh exit %d)", kHfVectorsRepo, rc);
            return false;
        }
    }
    if (out_dir) *out_dir = dest;
    return true;
}

}  /* namespace rad */
