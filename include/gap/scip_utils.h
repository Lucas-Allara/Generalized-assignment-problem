#ifndef SCIP_UTILS_H
#define SCIP_UTILS_H

#include <atomic>
#include <stdexcept>
#include <string>
#include <objscip/objscip.h>
#include <scip/scip.h>
#include <scip/scipdefplugins.h>

// turns a SCIP error code into an exception.
#define SCIP_CHECK(call)                                                              \
    do {                                                                              \
        SCIP_RETCODE scip_retcode_ = (call);                                          \
        if (scip_retcode_ != SCIP_OKAY)                                               \
            throw std::runtime_error("SCIP error " + std::to_string((int)scip_retcode_) \
                                     + " in " #call);                                 \
    } while (0)

// SCIP environment with the default plugins, silent and with a time limit (if positive).
inline SCIP* create_scip(double time_limit) {
    SCIP* scip = nullptr;
    SCIP_CHECK(SCIPcreate(&scip));
    SCIP_CHECK(SCIPincludeDefaultPlugins(scip));
    SCIP_CHECK(SCIPsetIntParam(scip, "display/verblevel", 0));
    if (time_limit > 0) SCIP_CHECK(SCIPsetRealParam(scip, "limits/time", time_limit));
    return scip;
}

// Event handler that interrupts the solving once another thread raises 'stop'. It
// checks the flag after every node and every LP, and calls SCIPinterruptSolve from
// the thread that solves, the only one allowed to touch this SCIP.
class Interrupter : public scip::ObjEventhdlr {
public:
    Interrupter(SCIP* scip, const std::atomic<bool>* stop)
        : scip::ObjEventhdlr(scip, "interrupter", "interrupts the solving on request of another thread"),
          stop_(stop) {}

    SCIP_DECL_EVENTINITSOL(scip_initsol) override {
        SCIP_CALL(SCIPcatchEvent(scip, EVENTS, eventhdlr, nullptr, nullptr));
        return SCIP_OKAY;
    }
    SCIP_DECL_EVENTEXITSOL(scip_exitsol) override {
        SCIP_CALL(SCIPdropEvent(scip, EVENTS, eventhdlr, nullptr, -1));
        return SCIP_OKAY;
    }
    SCIP_DECL_EVENTEXEC(scip_exec) override {
        if (stop_->load()) SCIP_CALL(SCIPinterruptSolve(scip));
        return SCIP_OKAY;
    }

private:
    static constexpr SCIP_EVENTTYPE EVENTS = SCIP_EVENTTYPE_LPEVENT | SCIP_EVENTTYPE_NODESOLVED;
    const std::atomic<bool>* stop_;
};

#endif
