/* submit_event.h -- Brilliance: the per-thread marker events rad_dev_submit records to make HIP
 * submit work held on a stream's card.
 *
 * A HIP event belongs to the card it was made on: the runtime refuses to record it on another
 * card's stream. A thread may submit streams on several cards (the step loop advances every
 * rank's rows from one thread), so each thread keeps one event per stream card, each created on
 * that stream's card. Process stop destroys every live marker event while HIP is still loaded;
 * thread exit destroys its own only while HIP is still safe to call. No HIP call is made after
 * stop.
 *
 * Templated on Api so the state machine runs against host fakes (win/tests/brt_copy_list_test.cpp).
 * Api provides:
 *   static bool halted();                    // process/atexit shutdown has begun
 *   static int  stream_device(void*, int*);  // 0 on success, *card set
 *   static int  create_on(int card, void**); // create an event on card; 0 on success
 *   static int  record(void* ev, void* s);   // 0 on success
 *   static void destroy(void* ev);           // best-effort destroy
 */
#pragma once

#include <map>
#include <mutex>
#include <vector>

namespace rad {

template<class Api>
class SubmitEvents {
public:
    bool submit(void* stream) {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_ || Api::halted()) return false;
        int card = -1;
        if (Api::stream_device(stream, &card) != 0 || card < 0) return false;
        auto it = events_.find(card);
        void* ev = it == events_.end() ? nullptr : it->second;
        if (!ev) {
            if (Api::create_on(card, &ev) != 0 || !ev) return false;
            events_[card] = ev;
        }
        return Api::record(ev, stream) == 0;
    }

    /* Thread exit: destroy only when HIP is still safe to call. */
    void detach() {
        if (!stopped_ && !Api::halted()) destroy_all();
        events_.clear();
        stopped_ = true;
    }

    /* Process stop hook: destroy now, during process_stop while HIP is still loaded, even though
     * process_stop_requested() already reads true inside the hook. */
    void shutdown() {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_) return;
        stopped_ = true;
        destroy_all();
    }

private:
    void destroy_all() {
        for (auto& kv : events_) Api::destroy(kv.second);
        events_.clear();
    }
    std::mutex mu_;  // only this thread and the stop hook enter this set
    std::map<int, void*> events_;
    bool stopped_ = false;
};

/* Protect set lifetime during shutdown. Ordinary submits on different threads never
 * hold the registry lock while calling HIP. */
template<class Api>
class SubmitRegistry {
public:
    static SubmitRegistry& instance() {
        static SubmitRegistry* r = new SubmitRegistry;
        return *r;
    }
    bool attach(SubmitEvents<Api>* set) {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_ || Api::halted()) return false;
        sets_.push_back(set);
        return true;
    }
    void detach(SubmitEvents<Api>* set) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = sets_.begin(); it != sets_.end(); ++it)
            if (*it == set) { sets_.erase(it); break; }
        set->detach();
    }
    void shutdown() {
        std::lock_guard<std::mutex> lk(mu_);
        if (stopped_) return;
        stopped_ = true;
        for (auto* set : sets_) set->shutdown();
        sets_.clear();
    }

private:
    std::mutex mu_;
    bool stopped_ = false;
    std::vector<SubmitEvents<Api>*> sets_;
};

template<class Api>
class ThreadSubmitEvents {
public:
    bool submit(void* stream) {
        auto& r = SubmitRegistry<Api>::instance();
        if (!attached_) {
            if (!r.attach(&set_)) return false;
            attached_ = true;
        }
        return set_.submit(stream);
    }
    ~ThreadSubmitEvents() {
        if (attached_) SubmitRegistry<Api>::instance().detach(&set_);
    }
    ThreadSubmitEvents() = default;
    ThreadSubmitEvents(const ThreadSubmitEvents&) = delete;
    ThreadSubmitEvents& operator=(const ThreadSubmitEvents&) = delete;

private:
    SubmitEvents<Api> set_;
    bool attached_ = false;
};

}  /* namespace rad */
