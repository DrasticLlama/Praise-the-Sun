#pragma once

// NV-DXVK start: RTX Remix integration for the D3D11 frontend
//
// Frame integration (this file's EndFrame / OnPresent / TriggerInjectRTX) mirrors the
// D3D9 sequence in d3d9_rtx.cpp, adapted to the D3D11 swapchain:
//
//   Present()
//     EndFrame(backbuffer, callInjectRtx=true)   -> Flush, then emit RtxContext::endFrame()
//                                                   (fallback inject, no-op if already injected)
//     Flush()                                    -> existing code, submits game + RTX work
//     acquire WSI image, blit backbuffer -> WSI image, HUD   (existing code)
//     OnPresent(wsiImage)                        -> emit RtxContext::onPresent() on the game's
//                                                   command stream (NOT on the present context)
//     SubmitPresent()                            -> existing code
//     IncrementReflexFrameId()
//
// The inject target is the D3D11 backbuffer image, never the WSI image: injectRTX() blits its
// final output to the target and requires matching extents.
//
// The diagnostic path (OnDraw) snapshots state at draw *submission* time, on the application
// thread, under the context lock. It never touches live context state from the CS thread.

#include <atomic>
#include <string>
#include <unordered_set>
#include <vector>

#include "d3d11_context_state.h"

namespace dxvk {

  class D3D11ImmediateContext;

  enum class D3D11RtxDrawKind : uint32_t {
    Draw,
    DrawIndexed,
    DrawInstanced,
    DrawIndexedInstanced,
  };

  struct D3D11RtxDrawArgs {
    D3D11RtxDrawKind kind              = D3D11RtxDrawKind::Draw;
    uint32_t         count             = 0;  // vertices or indices per instance
    uint32_t         instanceCount     = 1;
    uint32_t         startIndexOrVertex = 0;
    int32_t          baseVertex        = 0;
    uint32_t         startInstance     = 0;
  };

  class D3D11Rtx {

  public:

    explicit D3D11Rtx(D3D11ImmediateContext* pContext);

    /**
     * \brief Ends the frame on the game's command stream
     *
     * Must be called BEFORE the swapchain's existing Flush() in Present, so the
     * emitted command is part of the chunk that Flush submits.
     * \param [in] targetImage D3D11 backbuffer image (inject target)
     * \param [in] callInjectRtx Run the fallback injection
     */
    void EndFrame(const Rc<DxvkImage>& targetImage, bool callInjectRtx);

    /**
     * \brief Injects RTX now (e.g. at a 3D -> UI transition)
     * Flushes game work first so the submit containing injectRTX holds only RTX work.
     */
    void TriggerInjectRTX(const Rc<DxvkImage>& targetImage);

    /**
     * \brief Notifies the backend that a present is about to be submitted
     * \param [in] wsiImage Acquired swapchain image (used for screenshots only)
     */
    void OnPresent(const Rc<DxvkImage>& wsiImage);

    /**
     * \brief Increments the Reflex frame ID; call after every Reflex-related marker for the frame
     */
    void IncrementReflexFrameId() { ++m_reflexFrameId; }

    uint64_t GetReflexFrameId() const { return m_reflexFrameId; }

    /**
     * \brief Draw-call diagnostics (DXVK_D3D11_RTX_DIAG=1)
     *
     * Logs, once per unique shader/layout combination, everything needed to
     * identify geometry and camera data in a title. Called on the application thread.
     */
    void OnDraw(const D3D11ContextState& state, const D3D11RtxDrawArgs& args);

    bool IsDiagEnabled() const { return m_diagEnabled; }

  private:

    D3D11ImmediateContext*  m_ctx;
    uint64_t                m_reflexFrameId = 0;

    // Diagnostics (application thread only)
    bool                    m_diagEnabled   = false;
    uint32_t                m_diagMaxCombos = 400;
    uint32_t                m_diagFrame     = 0;
    uint32_t                m_diagDrawsThisFrame = 0;
    uint32_t                m_diagCombosLogged   = 0;
    std::unordered_set<size_t> m_diagSeen;

    void LogDrawCombo(const D3D11ContextState& state, const D3D11RtxDrawArgs& args);
    void LogConstantBuffers(const char* stage, const D3D11ConstantBufferBindings& cbs);

  };

}
// NV-DXVK end
