/* media_admission_test.cpp -- Brilliance: a request's media is admitted before it is worked on.
 *
 * A full queue, a full media budget (core/mm/media_budget.h) and a client that left each answer
 * with their own status, the refused request reaches no expensive step, and the next request is
 * served once there is room. The processor, the PDF reader and the models are the fakes. */
#include "server_fakes.h"
#include "gen/filter.h"
#include "mm/media.h"
#include "mm/media_budget.h"
#include "server/documents.h"

#include <atomic>
#include <string>
#include <vector>

namespace {

/* One of the process's budgets under other limits for a case. Nothing waits. */
struct Budget {
    mm::MediaBudget&      b;
    mm::MediaBudgetLimits before;
    Budget(mm::MediaBudget& b_, int64_t bytes) : b(b_) {
        mm::MediaBudgetLimits l;
        l.bytes = bytes;
        l.slots = 4;
        l.wait_ms = 0;
        before = b.set_limits(l);
    }
    ~Budget() { b.set_limits(before); }
};

/* A processor whose items hold `n_px` values, or that refuses with `status`. */
struct FakeMedia : FakeMultimodal {
    size_t n_px = 0;
    int    status = RAD_OK;
    bool   poll = false;      /* refuse as cancelled when the request's client is gone */
    int prepare(MediaKind k, const std::vector<uint8_t>& bytes, const MediaOpts& opts,
                std::shared_ptr<mm::Item>* out, std::string* why) override {
        if (const int r = FakeMultimodal::prepare(k, bytes, opts, out, why); r < 0) return r;
        const int s = poll && mm::MediaCancelScope::cancelled() ? (int)RAD_E_CANCELLED : status;
        if (s < 0) {
            out->reset();
            *why = "the fake refused";
            return s;
        }
        (*out)->pixels.assign(n_px, 0);
        return RAD_OK;
    }
};

std::string pictures(int n, bool stream = false) {
    const std::string png = "\x89PNG fake";
    json parts = json::array({ json{ { "type", "text" }, { "text", "Look" } } });
    for (int i = 0; i < n; ++i)
        parts.push_back(json{ { "type", "image_url" },
                              { "image_url", { { "url", "data:image/png;base64," +
                                                            base64_encode(png.data(), png.size()) } } } });
    return json{ { "messages", json::array({ json{ { "role", "user" }, { "content", parts } } }) },
                 { "stream", stream } }.dump();
}

/* A chat body through the parser alone. */
struct Parse {
    OaiRequest r;
    ApiError   e;
    int        rc = 0;
    Parse(Fixture& f, IMultimodal* mm, const std::string& body, DocReader* docs = nullptr,
          std::function<bool()> full = nullptr) {
        OaiDeps d = f.odeps();
        d.mm = mm;
        d.docs = docs;
        OaiLimits lim = f.limits();
        lim.allow_image = true;
        lim.queue_full = std::move(full);
        rc = parse_chat_request(body, d, lim, &r, &e);
    }
};

struct CountingReader : DocReader {
    int n = 0;
    static DocOptions on() { DocOptions o; o.enabled = true; return o; }
    CountingReader() : DocReader(on()) {}
    int run(const std::vector<uint8_t>&, int64_t page_pixels, int64_t, DocPages* out, DocError*,
            int64_t*, std::string*) override {
        ++n;
        DocPage p;
        p.text = "Alpha";
        if (page_pixels > 0) { p.w = p.h = 32; p.png = { 'P', 'N', 'G' }; }
        out->push_back(std::move(p));
        return RAD_OK;
    }
};

std::string document(const std::string& pdf) {
    const json part = { { "type", "file" },
                        { "file", { { "filename", "a.pdf" },
                                    { "file_data", base64_encode(pdf.data(), pdf.size()) } } } };
    return json{ { "messages", json::array({ json{ { "role", "user" },
                                                   { "content", json::array({ part }) } } }) } }.dump();
}

struct EchoFilter final : IImageFilter {
    gen::FilterInfo inf;
    int n = 0;
    int64_t held = -1;        /* the hold budget while the request is the model's */
    EchoFilter() {
        inf.name = "fake-upscaler";
        inf.scale = 1;
        inf.scales = 1u << 1;
        inf.tile = 64;
        inf.max_pixels = 1 << 20;
    }
    const gen::FilterInfo& info() const override { return inf; }
    int submit(std::unique_ptr<gen::FilterRequest> r, std::string*) override {
        ++n;
        held = mm::media_hold_budget().used();
        r->ticket->set_picture(mm::FrameRGBA(r->picture));
        r->ticket->finish(RAD_OK);
        return RAD_OK;
    }
    int64_t queued() const override { return 0; }
    int64_t running() const override { return 0; }
};

}  /* namespace */

/* ================================================================== the queue */

TEST(a_full_queue_refuses_a_picture_before_it_is_prepared) {
    FakeMedia mm;
    Fixture f(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.queue_depth = 1;
        o.allow_image = true;
        d.mm = &mm;
    } });
    f.sched.hang = true;
    std::atomic<bool> never{false};
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/chat/completions";
    q.body = R"({"messages":[{"role":"user","content":"hi"}],"stream":true})";
    q.closed = [&never] { return never.load(); };
    HttpResponse live = f.srv->router().dispatch(q);
    REQUIRE_EQ(live.status, 200);
    REQUIRE_EQ(f.srv->in_flight(), (int64_t)1);

    HttpResponse r = f.post("/v1/chat/completions", pictures(1));
    CHECK_EQ(r.status, 429);
    CHECK_EQ(json::parse(r.body)["error"]["code"].get<std::string>(), std::string("server_overloaded"));
    CHECK(mm.got.empty());
    /* Rendering a prompt queues nothing, so it does not ask. */
    CHECK_EQ(f.post("/apply-template", pictures(1)).status, 200);
    const size_t seen = mm.got.size();

    if (live.on_close) live.on_close(false);
    f.sched.join_all();
    CHECK_EQ(f.srv->in_flight(), (int64_t)0);
    f.sched.hang = false;
    r = f.post("/v1/chat/completions", pictures(1));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(mm.got.size(), seen + 1);
}

TEST(a_full_queue_refuses_a_document_before_it_is_read) {
    Fixture f;
    FakeMedia mm;
    CountingReader docs;
    bool full = true;
    const std::string body = document("%PDF-1.7\nfake");
    {
        Parse p(f, &mm, body, &docs, [&] { return full; });
        CHECK(p.rc < 0);
        CHECK_EQ(p.e.status, 429);
        CHECK_EQ(docs.n, 0);
    }
    full = false;
    Parse p(f, &mm, body, &docs, [&] { return full; });
    CHECK_EQ(p.rc, RAD_OK);
    CHECK_EQ(docs.n, 1);
}

/* ================================================================== the budgets */

TEST(a_preparation_refused_for_room_or_a_lost_client_is_not_the_files_fault) {
    FakeMedia mm;
    Fixture f(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.allow_image = true;
        d.mm = &mm;
    } });
    mm.status = RAD_E_FULL;
    CHECK_EQ(f.post("/v1/chat/completions", pictures(1)).status, 429);
    mm.status = RAD_E_INVAL;
    HttpResponse r = f.post("/v1/chat/completions", pictures(1));
    CHECK_EQ(r.status, 400);
    CHECK(json::parse(r.body)["error"]["message"].get<std::string>().find("could not be used") !=
          std::string::npos);
    mm.status = RAD_OK;
    mm.poll = true;
    HttpRequest q;
    q.method = "POST";
    q.path = "/v1/chat/completions";
    q.body = pictures(1);
    q.closed = [] { return true; };
    CHECK_EQ(f.srv->router().dispatch(q).status, 499);
    CHECK(f.sched.submitted.empty());
    CHECK_EQ(f.srv->in_flight(), (int64_t)0);
    CHECK_EQ(f.post("/v1/chat/completions", pictures(1)).status, 200);
}

TEST(prepared_media_is_counted_until_its_request_is_gone) {
    mm::MediaBudget& b = mm::media_hold_budget();
    Budget limits(b, 1000);
    Fixture f;
    FakeMedia mm;
    mm.n_px = 200;                                       /* 400 bytes a picture */
    {
        Parse first(f, &mm, pictures(2));
        REQUIRE_EQ(first.rc, RAD_OK);
        CHECK_EQ(b.used(), (int64_t)800);
        Parse second(f, &mm, pictures(1));
        CHECK_EQ(second.e.status, 429);
        CHECK(second.rc < 0);
        /* The encoder read one item's pixels (engine_mm.cpp). */
        first.r.prompts[0].media->items[0].item->hold.reset();
        CHECK_EQ(b.used(), (int64_t)400);
        Parse third(f, &mm, pictures(1));
        CHECK_EQ(third.rc, RAD_OK);
    }
    CHECK_EQ(b.used(), (int64_t)0);
    {
        /* Over the budget alone: no wait would serve it. */
        Parse big(f, &mm, pictures(3));
        CHECK(big.rc < 0);
        CHECK_EQ(big.e.status, 400);
    }
    CHECK_EQ(b.used(), (int64_t)0);
    Parse again(f, &mm, pictures(2));
    CHECK_EQ(again.rc, RAD_OK);
}

TEST(a_pdf_is_read_within_the_decode_budget) {
    mm::MediaBudget& b = mm::media_budget();
    // Reserve the reader's allowance in the accounting fixture. No PDF process runs.
    Budget limits(b, DocOptions{}.reader_mem_mib << 20);
    Fixture f;
    FakeMedia mm;
    CountingReader docs;
    const std::string one = document("%PDF-1.7\none"), two = document("%PDF-1.7\ntwo");
    {
        Parse p(f, &mm, one, &docs);
        REQUIRE_EQ(p.rc, RAD_OK);
        CHECK_EQ(docs.n, 1);
        CHECK_EQ(b.used(), (int64_t)0);
    }
    std::string why;
    mm::MediaLease all;
    REQUIRE_EQ(b.acquire(b.capacity(), 1, &all, &why), RAD_OK);
    {
        Parse p(f, &mm, two, &docs);
        CHECK(p.rc < 0);
        CHECK_EQ(p.e.status, 429);
        CHECK_EQ(docs.n, 1);
    }
    {
        Parse p(f, &mm, one, &docs);                     /* the cache reads nothing */
        CHECK_EQ(p.rc, RAD_OK);
    }
    all.reset();
    Parse p(f, &mm, two, &docs);
    CHECK_EQ(p.rc, RAD_OK);
    CHECK_EQ(docs.n, 2);
}

TEST(a_filters_picture_is_decoded_and_held_within_the_budgets) {
    if (!mm::decoder_available()) SKIP("image codec unavailable");
    std::vector<uint8_t> pixels(12 * 7 * 3, 64), png;
    std::string why;
    REQUIRE_EQ(mm::encode_image(pixels.data(), 12, 7, 3, "png", 0, &png, &why), RAD_OK);
    EchoFilter filter;
    Fixture f(Fixture::Tweak{ [&](ServerOptions& o, Deps& d) {
        o.filter_model = true;
        d.filter = &filter;
    } });
    auto send = [&](const std::string& file) {
        HttpRequest q;
        q.method = "POST";
        q.path = "/v1/images/edits";
        q.form = { { "image", "a.png", "image/png", file } };
        return f.srv->router().dispatch(q).status;
    };
    const std::string good(png.begin(), png.end());
    mm::MediaBudget& decode = mm::media_budget();
    mm::MediaBudget& hold = mm::media_hold_budget();
    Budget d(decode, (int64_t)64 << 20), h(hold, 1000);
    mm::MediaLease all;
    REQUIRE_EQ(decode.acquire((int64_t)64 << 20, 1, &all, &why), RAD_OK);
    CHECK_EQ(send(good), 429);
    all.reset();
    REQUIRE_EQ(hold.acquire(1000, 0, &all, &why), RAD_OK);
    CHECK_EQ(send(good), 429);
    all.reset();
    CHECK_EQ(send("not a picture"), 400);
    CHECK_EQ(filter.n, 0);
    CHECK_EQ(f.srv->in_flight(), (int64_t)0);
    CHECK_EQ(send(good), 200);
    CHECK_EQ(filter.n, 1);
    CHECK_EQ(filter.held, (int64_t)(12 * 7 * 4));
    CHECK_EQ(hold.used(), (int64_t)0);
    CHECK_EQ(decode.used(), (int64_t)0);
    CHECK_EQ(f.srv->in_flight(), (int64_t)0);
}

TEST(a_recording_is_held_within_the_budget) {
    mm::MediaBudget& hold = mm::media_hold_budget();
    Budget limits(hold, 40000);
    FakeScheduler sched;
    FakeTokenizer tok;
    FakeAudio audio;
    SpeechFormat fmt;
    fmt.transcribe_prompt = "<s>{context}|{audio}|{language}";
    fmt.language_prompt = "lang {language}<t>";
    fmt.transcript_open = "<t>";
    fmt.language_lead = "lang ";
    fmt.languages = { { "en", "English" } };
    sched.reply = "lang English<t> hello";
    Deps d;
    d.sched = &sched;
    d.tok = &tok;
    d.mm = &audio;
    d.speech = &fmt;
    ServerOptions o;
    o.model_id = "asr-model";
    o.max_seqs = 4;
    auto srv = std::make_unique<Server>(d, o);
    auto send = [&] {
        HttpRequest q;
        q.method = "POST";
        q.path = "/v1/audio/transcriptions";
        q.form = { { "file", "a.wav", "audio/wav", tone(8000) } };   /* 32000 bytes of samples */
        return srv->router().dispatch(std::move(q)).status;
    };
    mm::MediaLease other;
    CHECK(hold.try_acquire(10000, &other));
    CHECK_EQ(send(), 429);
    CHECK(audio.clips.empty());
    other.reset();
    CHECK_EQ(send(), 200);
    sched.join_all();
    srv.reset();
    CHECK_EQ(hold.used(), (int64_t)0);
}
