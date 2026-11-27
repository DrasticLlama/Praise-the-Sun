#pragma once

#include "d3d11_device_child.h"

#include "../d3d10/d3d10_input_layout.h"

namespace dxvk {
  
  class D3D11Device;

  // NV-DXVK start: Preserved D3D11 input element metadata for RTX geometry classification
  /**
   * \brief Original D3D11 input element description
   *
   * Kept alongside the Vulkan attribute/binding lists, which discard
   * semantics. Strings are copied, as the application's descriptor
   * memory is only valid during CreateInputLayout.
   */
  struct D3D11InputElementInfo {
    std::string             semanticName;
    uint32_t                semanticIndex     = 0;
    uint32_t                inputSlot         = 0;
    DXGI_FORMAT             dxgiFormat        = DXGI_FORMAT_UNKNOWN;
    VkFormat                vkFormat          = VK_FORMAT_UNDEFINED;
    uint32_t                byteOffset        = 0;   // Resolved: D3D11_APPEND_ALIGNED_ELEMENT is already expanded
    bool                    perInstance       = false;
    uint32_t                instanceStepRate  = 0;
    bool                    matchedByShader   = false;
    uint32_t                shaderRegister    = 0;   // Vulkan input location, valid if matchedByShader
  };
  // NV-DXVK end
  
  class D3D11InputLayout : public D3D11DeviceChild<ID3D11InputLayout> {
    
  public:
    
    D3D11InputLayout(
            D3D11Device*          pDevice,
            uint32_t              numAttributes,
      const DxvkVertexAttribute*  pAttributes,
            uint32_t              numBindings,
      const DxvkVertexBinding*    pBindings,
      // NV-DXVK start: Optional preserved input element metadata
      std::vector<D3D11InputElementInfo>&& elements = {});
      // NV-DXVK end
    
    ~D3D11InputLayout();
    
    HRESULT STDMETHODCALLTYPE QueryInterface(
            REFIID                riid,
            void**                ppvObject) final;
    
    void BindToContext(
      const Rc<DxvkContext>&      ctx);
    
    bool Compare(
      const D3D11InputLayout*     pOther) const;
    
    D3D10InputLayout* GetD3D10Iface() {
      return &m_d3d10;
    }

    // NV-DXVK start
    /**
     * \brief Original input elements, in declaration order
     * Includes elements the vertex shader does not consume.
     */
    const std::vector<D3D11InputElementInfo>& GetElements() const {
      return m_elements;
    }

    /**
     * \brief Finds an element by semantic (case-insensitive name)
     * \returns Element, or nullptr if the layout has no such semantic
     */
    const D3D11InputElementInfo* FindElement(
      const char*                 pSemanticName,
            uint32_t              semanticIndex) const;
    // NV-DXVK end
    
  private:
    
    std::vector<DxvkVertexAttribute> m_attributes;
    std::vector<DxvkVertexBinding>   m_bindings;

    // NV-DXVK start
    std::vector<D3D11InputElementInfo> m_elements;
    // NV-DXVK end

    D3D10InputLayout m_d3d10;
    
  };
  
}
