#include "d3d11_rtx.h"
#include "d3d11_context_imm.h"
#include "d3d11_device.h"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "../dxvk/rtx_render/rtx_context.h"
#include "../util/util_env.h"
#include "../util/util_once.h"

// NV-DXVK start
namespace dxvk {

  namespace {

    const char* TopologyName(D3D11_PRIMITIVE_TOPOLOGY t) {
      switch (t) {
        case D3D11_PRIMITIVE_TOPOLOGY_POINTLIST:                   return "PointList";
        case D3D11_PRIMITIVE_TOPOLOGY_LINELIST:                    return "LineList";
        case D3D11_PRIMITIVE_TOPOLOGY_LINESTRIP:                   return "LineStrip";
        case D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST:                return "TriangleList";
        case D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP:               return "TriangleStrip";
        case D3D11_PRIMITIVE_TOPOLOGY_LINELIST_ADJ:                return "LineListAdj";
        case D3D11_PRIMITIVE_TOPOLOGY_LINESTRIP_ADJ:               return "LineStripAdj";
        case D3D11_PRIMITIVE_TOPOLOGY_TRIANGLELIST_ADJ:            return "TriangleListAdj";
        case D3D11_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP_ADJ:           return "TriangleStripAdj";
        case D3D11_PRIMITIVE_TOPOLOGY_UNDEFINED:                   return "Undefined";
        default:                                                   return "Patchlist/Other";
      }
    }

    const char* DrawKindName(D3D11RtxDrawKind k) {
      switch (k) {
        case D3D11RtxDrawKind::Draw:                 return "Draw";
        case D3D11RtxDrawKind::DrawIndexed:          return "DrawIndexed";
        case D3D11RtxDrawKind::DrawInstanced:        return "DrawInstanced";
        case D3D11RtxDrawKind::DrawIndexedInstanced: return "DrawIndexedInstanced";
      }
      return "?";
    }

    inline void HashCombine(size_t& seed, size_t v) {
      seed ^= v + 0x9e3779b97f4a7c15ull + (seed << 6) + (seed >> 2);
    }

    inline bool Near(float a, float b, float eps) {
      return std::fabs(a - b) <= eps;
    }

    std::string FloatRow(const float* f, uint32_t n) {
      std::string s;
      for (uint32_t i = 0; i < n; i++) {
        if (i) s += ", ";
        s += str::format(f[i]);
      }
      return s;
    }

    /**
     * \brief Scans a constant buffer range for 4x4 matrix candidates
     *
     * HLSL constant buffer rows start on 16 byte boundaries, so every
     * float4 row is a potential matrix start. Candidates are classified by
     * structural pattern only. Whether a candidate is row- or column-major
     * in memory is reported as "w-col" / "w-row" and must be interpreted
     * against the actual shader, not assumed.
     */
    void ScanMatrices(const char* tag, const float* f, uint32_t floatCount) {
      constexpr uint32_t MaxPerKind = 6;
      uint32_t nProj = 0, nRigid = 0;

      for (uint32_t r = 0; r + 16 <= floatCount; r += 4) {
        const float* m = f + r;

        bool ok = true;
        bool allZero = true;
        for (uint32_t i = 0; i < 16 && ok; i++) {
          ok = std::isfinite(m[i]) && std::fabs(m[i]) < 1.0e7f;
          allZero = allZero && (m[i] == 0.0f);
        }
        if (!ok || allZero)
          continue;

        const uint32_t byteOffset = r * 4u;

        // Perspective-projection structure.
        //   w-col: m[3]=m[7]=0, |m[11]|=1, m[15]=0   (w taken from z)
        //   w-row: m[12]=m[13]=0, |m[14]|=1, m[15]=0
        const bool diagNonZero = m[0] != 0.0f && m[5] != 0.0f;
        const bool projWCol = diagNonZero && Near(m[3], 0, 1e-4f) && Near(m[7], 0, 1e-4f)
                           && Near(std::fabs(m[11]), 1.0f, 1e-3f) && Near(m[15], 0, 1e-4f);
        const bool projWRow = diagNonZero && Near(m[12], 0, 1e-4f) && Near(m[13], 0, 1e-4f)
                           && Near(std::fabs(m[14]), 1.0f, 1e-3f) && Near(m[15], 0, 1e-4f);

        if ((projWCol || projWRow) && nProj < MaxPerKind) {
          nProj++;
          Logger::info(str::format("    ", tag, " +", byteOffset, " PROJ-like (",
            projWCol ? "w-col" : "w-row", "): [", FloatRow(m, 16), "]"));
          continue;
        }

        // Rigid/affine structure: orthonormal 3x3 rows plus a homogeneous row/column.
        auto dot3 = [](const float* a, const float* b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; };
        const float* r0 = m + 0; const float* r1 = m + 4; const float* r2 = m + 8;
        const bool ortho = Near(dot3(r0, r0), 1.0f, 2e-2f) && Near(dot3(r1, r1), 1.0f, 2e-2f)
                        && Near(dot3(r2, r2), 1.0f, 2e-2f) && Near(dot3(r0, r1), 0.0f, 2e-2f)
                        && Near(dot3(r0, r2), 0.0f, 2e-2f) && Near(dot3(r1, r2), 0.0f, 2e-2f);
        const bool affRowT = Near(m[3], 0, 1e-4f) && Near(m[7], 0, 1e-4f) && Near(m[11], 0, 1e-4f) && Near(m[15], 1, 1e-4f);
        const bool affColT = Near(m[12], 0, 1e-4f) && Near(m[13], 0, 1e-4f) && Near(m[14], 0, 1e-4f) && Near(m[15], 1, 1e-4f);

        if (ortho && (affRowT || affColT) && nRigid < MaxPerKind) {
          nRigid++;
          Logger::info(str::format("    ", tag, " +", byteOffset, " RIGID-like (translation in ",
            affRowT ? "m[12..14]" : "m[3,7,11]", "): [", FloatRow(m, 16), "]"));
        }
      }
    }

  }


  D3D11Rtx::D3D11Rtx(D3D11ImmediateContext* pContext)
  : m_ctx(pContext) {
    m_diagEnabled = env::getEnvVar("DXVK_D3D11_RTX_DIAG") == "1";

    const std::string maxCombos = env::getEnvVar("DXVK_D3D11_RTX_DIAG_MAX");
    if (!maxCombos.empty()) {
      const long v = std::strtol(maxCombos.c_str(), nullptr, 10);
      if (v > 0)
        m_diagMaxCombos = uint32_t(v);
    }

    if (m_diagEnabled) {
      Logger::info(str::format("D3D11Rtx: draw diagnostics enabled (max unique combos: ", m_diagMaxCombos, ")"));
    }
  }


  void D3D11Rtx::EndFrame(const Rc<DxvkImage>& targetImage, bool callInjectRtx) {
    if (m_diagEnabled) {
      if (m_diagFrame < 120 || (m_diagFrame % 600) == 0) {
        Logger::info(str::format("D3D11Rtx: frame ", m_diagFrame, ": draws=", m_diagDrawsThisFrame,
          " uniqueCombosLogged=", m_diagCombosLogged));
      }
      m_diagFrame++;
      m_diagDrawsThisFrame = 0;
    }

    // injectRTX() blits its result into the target, which cannot be multisampled.
    if (callInjectRtx && targetImage != nullptr
     && targetImage->info().sampleCount != VK_SAMPLE_COUNT_1_BIT) {
      ONCE(Logger::warn("D3D11Rtx: Backbuffer is multisampled, RTX injection disabled for this swapchain."));
      callInjectRtx = false;
    }

    // Flush earlier game work so the submit that contains injectRTX only holds RTX work
    // (the backend marks that whole submit for Reflex). Same as D3D9Rtx::EndFrame.
    m_ctx->Flush();

    auto lock = m_ctx->LockContext();

    m_ctx->EmitCs([
      cReflexFrameId = m_reflexFrameId,
      cTargetImage   = targetImage,
      cCallInjectRtx = callInjectRtx
    ] (DxvkContext* ctx) {
      static_cast<RtxContext*>(ctx)->endFrame(cReflexFrameId, cTargetImage, cCallInjectRtx);
    });
  }


  void D3D11Rtx::TriggerInjectRTX(const Rc<DxvkImage>& targetImage) {
    m_ctx->Flush();

    auto lock = m_ctx->LockContext();

    m_ctx->EmitCs([
      cReflexFrameId = m_reflexFrameId,
      cTargetImage   = targetImage
    ] (DxvkContext* ctx) {
      static_cast<RtxContext*>(ctx)->injectRTX(cReflexFrameId, cTargetImage);
    });
  }


  void D3D11Rtx::OnPresent(const Rc<DxvkImage>& wsiImage) {
    auto lock = m_ctx->LockContext();

    m_ctx->EmitCs([cWsiImage = wsiImage] (DxvkContext* ctx) {
      static_cast<RtxContext*>(ctx)->onPresent(cWsiImage);
    });
  }


  void D3D11Rtx::OnDraw(const D3D11ContextState& state, const D3D11RtxDrawArgs& args) {
    if (!m_diagEnabled)
      return;

    m_diagDrawsThisFrame++;

    if (m_diagCombosLogged >= m_diagMaxCombos)
      return;

    // Identify the combination of shaders, layout and geometry format.
    std::string vsKey, psKey;

    if (state.vs.shader != nullptr) {
      auto shader = state.vs.shader->GetCommonShader()->GetShader();
      if (shader != nullptr) vsKey = shader->getShaderKey().toString();
    }

    if (state.ps.shader != nullptr) {
      auto shader = state.ps.shader->GetCommonShader()->GetShader();
      if (shader != nullptr) psKey = shader->getShaderKey().toString();
    }

    size_t key = 0;
    HashCombine(key, std::hash<std::string>()(vsKey));
    HashCombine(key, std::hash<std::string>()(psKey));
    HashCombine(key, reinterpret_cast<size_t>(state.ia.inputLayout.ptr()));
    HashCombine(key, size_t(state.ia.primitiveTopology));
    HashCombine(key, size_t(args.kind));
    HashCombine(key, size_t(state.ia.indexBuffer.format));

    for (uint32_t i = 0; i < 8; i++)
      HashCombine(key, size_t(state.ia.vertexBuffers[i].stride));

    if (!m_diagSeen.insert(key).second)
      return;

    m_diagCombosLogged++;
    LogDrawCombo(state, args);

    if (m_diagCombosLogged == m_diagMaxCombos) {
      Logger::info("D3D11Rtx: diagnostic combo limit reached, no further unique draws will be logged "
                   "(raise DXVK_D3D11_RTX_DIAG_MAX to see more).");
    }
  }


  void D3D11Rtx::LogDrawCombo(const D3D11ContextState& state, const D3D11RtxDrawArgs& args) {
    Logger::info(str::format("D3D11Rtx draw combo #", m_diagCombosLogged, " (frame ", m_diagFrame, ")"));

    Logger::info(str::format("  ", DrawKindName(args.kind),
      " count=", args.count, " instances=", args.instanceCount,
      " start=", args.startIndexOrVertex, " baseVertex=", args.baseVertex,
      " topology=", TopologyName(state.ia.primitiveTopology)));

    if (state.vs.shader != nullptr) {
      auto shader = state.vs.shader->GetCommonShader()->GetShader();
      Logger::info(str::format("  VS: ", shader != nullptr ? shader->getShaderKey().toString() : std::string("<null>")));
    } else {
      Logger::info("  VS: <none>");
    }

    if (state.ps.shader != nullptr) {
      auto shader = state.ps.shader->GetCommonShader()->GetShader();
      Logger::info(str::format("  PS: ", shader != nullptr ? shader->getShaderKey().toString() : std::string("<null>")));
    } else {
      Logger::info("  PS: <none>");
    }

    Logger::info(str::format("  stages: GS=", state.gs.shader != nullptr, " HS=", state.hs.shader != nullptr,
      " DS=", state.ds.shader != nullptr));

    // Index buffer
    if (args.kind == D3D11RtxDrawKind::DrawIndexed || args.kind == D3D11RtxDrawKind::DrawIndexedInstanced) {
      const D3D11IndexBufferBinding& ib = state.ia.indexBuffer;
      Logger::info(str::format("  IB: ", ib.buffer != nullptr ? "bound" : "<none>",
        " format=", uint32_t(ib.format), ib.format == DXGI_FORMAT_R16_UINT ? "(R16)" : (ib.format == DXGI_FORMAT_R32_UINT ? "(R32)" : ""),
        " offset=", ib.offset,
        ib.buffer != nullptr ? str::format(" bytes=", ib.buffer->Desc()->ByteWidth,
                                           " cpuVisible=", ib.buffer->GetMapMode() == D3D11_COMMON_BUFFER_MAP_MODE_DIRECT) : std::string()));
    }

    // Input layout elements, each paired with its vertex buffer binding.
    if (state.ia.inputLayout == nullptr) {
      Logger::info("  Input layout: <none> (vertex pulling or SV_VertexID-only)");
    } else {
      Logger::info("  Input layout:");

      for (const auto& e : state.ia.inputLayout->GetElements()) {
        const D3D11VertexBufferBinding& vb = state.ia.vertexBuffers[e.inputSlot < state.ia.vertexBuffers.size() ? e.inputSlot : 0];

        Logger::info(str::format("    ", e.semanticName, "#", e.semanticIndex,
          " slot=", e.inputSlot, " dxgiFmt=", uint32_t(e.dxgiFormat), " off=", e.byteOffset,
          e.perInstance ? " PER_INSTANCE" : "", e.matchedByShader ? "" : " (unused by VS)",
          " | vb stride=", vb.stride, " vbOffset=", vb.offset,
          vb.buffer != nullptr ? str::format(" vbBytes=", vb.buffer->Desc()->ByteWidth,
                                             " cpuVisible=", vb.buffer->GetMapMode() == D3D11_COMMON_BUFFER_MAP_MODE_DIRECT,
                                             " usage=", uint32_t(vb.buffer->Desc()->Usage))
                               : std::string(" vb=<none>")));
      }
    }

    // Output state, useful to separate the 3D scene from UI passes.
    uint32_t numRtv = 0;
    for (const auto& rtv : state.om.renderTargetViews)
      if (rtv != nullptr) numRtv++;

    D3D11_DEPTH_STENCIL_DESC dsDesc = { };
    const bool haveDs = state.om.dsState != nullptr;
    if (haveDs)
      state.om.dsState->GetDesc(&dsDesc);

    const D3D11_VIEWPORT& vp = state.rs.viewports[0];

    Logger::info(str::format("  OM: rtvs=", numRtv, " dsv=", state.om.depthStencilView != nullptr,
      " depthTest=", haveDs ? uint32_t(dsDesc.DepthEnable) : 1u,
      " depthWrite=", haveDs ? uint32_t(dsDesc.DepthWriteMask != D3D11_DEPTH_WRITE_MASK_ZERO) : 1u,
      " viewport0=", vp.Width, "x", vp.Height));

    // Pixel shader texture bindings.
    uint32_t numSrv = 0;
    for (uint32_t i = 0; i < state.ps.shaderResources.views.size(); i++) {
      const auto& srv = state.ps.shaderResources.views[i];
      if (srv == nullptr)
        continue;
      numSrv++;
      Logger::info(str::format("    PS SRV[", i, "] resourceType=", uint32_t(srv->GetResourceType())));
    }
    if (numSrv == 0)
      Logger::info("    PS SRVs: none");

    LogConstantBuffers("VS", state.vs.constantBuffers);
    LogConstantBuffers("PS", state.ps.constantBuffers);
  }


  void D3D11Rtx::LogConstantBuffers(const char* stage, const D3D11ConstantBufferBindings& cbs) {
    for (uint32_t i = 0; i < cbs.size(); i++) {
      const D3D11ConstantBufferBinding& b = cbs[i];

      if (b.buffer == nullptr)
        continue;

      const D3D11_BUFFER_DESC* desc = b.buffer->Desc();
      const bool cpuVisible = b.buffer->GetMapMode() == D3D11_COMMON_BUFFER_MAP_MODE_DIRECT;

      Logger::info(str::format("  ", stage, " CB[", i, "] bytes=", desc->ByteWidth,
        " constOffset=", b.constantOffset, " constCount=", b.constantCount,
        " usage=", uint32_t(desc->Usage), " cpuVisible=", cpuVisible));

      if (!cpuVisible)
        continue;

      // The slice the application last wrote is the one a draw issued now will read.
      const DxvkBufferSliceHandle slice = b.buffer->GetMappedSlice();
      const uint8_t* base = reinterpret_cast<const uint8_t*>(slice.mapPtr);

      if (base == nullptr)
        continue;

      const uint32_t byteOffset = b.constantOffset * 16u;
      uint32_t byteLen = desc->ByteWidth > byteOffset ? desc->ByteWidth - byteOffset : 0u;

      if (b.constantCount != 0u)
        byteLen = std::min(byteLen, b.constantCount * 16u);

      if (slice.length != VK_WHOLE_SIZE)
        byteLen = static_cast<uint32_t>(std::min<uint64_t>(byteLen, slice.length > byteOffset ? slice.length - byteOffset : 0u));

      if (byteLen < 64u)
        continue;

      float f[4096 * 4];
      const uint32_t floatCount = std::min<uint32_t>(byteLen / 4u, 4096u * 4u);
      std::memcpy(f, base + byteOffset, floatCount * sizeof(float));

      ScanMatrices(str::format(stage, " CB[", i, "]").c_str(), f, floatCount);
    }
  }

}
// NV-DXVK end
