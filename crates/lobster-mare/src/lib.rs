//! Maré: arquitetura de LLM nativa em orçamento de bytes.
//!
//! Desenho completo em `docs/arquitetura.md`. Este crate, por enquanto,
//! guarda só a configuração do protótipo Maré-1 e os interruptores de
//! ablação: cada peça entra uma por vez, medida contra o controle.

/// Tipo de camada do tronco.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    /// Delta net com estado fixo: contexto longo barato.
    Recurrent,
    /// Atenção completa periódica (híbrido simples, etapa 2 da ablação).
    Attention,
    /// Memória de páginas aprendida (etapa 3 da ablação).
    PageMemory,
}

/// Configuração do modelo. Os campos booleanos são os interruptores de
/// ablação: ligar uma peça por vez e medir contra o controle.
#[derive(Debug, Clone)]
pub struct MareConfig {
    pub vocab_size: usize,
    pub dim: usize,
    /// Padrão de camadas, repetido até fechar o tronco.
    pub layer_pattern: Vec<LayerKind>,
    pub layers: usize,
    /// Especialistas do MoE; 0 desliga e usa MLP denso.
    pub moe_experts: usize,
    pub moe_top_k: usize,
    /// Tokens previstos pela cabeça MTP; 0 desliga.
    pub mtp_tokens: usize,
    /// Roteador de profundidade por token.
    pub adaptive_compute: bool,
    /// Treino ciente de quantização (nascer Q4).
    pub quantization_aware: bool,
    /// Pesos dos termos de custo na perda: bytes ativos e memória.
    pub cost_weight_active_bytes: f32,
    pub cost_weight_memory: f32,
}

impl MareConfig {
    /// Protótipo Maré-1: ~10M de parâmetros, vocabulário enxuto e
    /// embedding amarrado com a saída.
    pub fn mare_1() -> Self {
        Self {
            vocab_size: 8_192,
            dim: 224,
            layer_pattern: vec![
                LayerKind::Recurrent,
                LayerKind::Recurrent,
                LayerKind::Recurrent,
                LayerKind::PageMemory,
            ],
            layers: 12,
            moe_experts: 4,
            moe_top_k: 2,
            mtp_tokens: 3,
            adaptive_compute: true,
            quantization_aware: true,
            cost_weight_active_bytes: 0.0,
            cost_weight_memory: 0.0,
        }
    }

    /// Controle GPT puro do mesmo tamanho, para a régua da ablação.
    pub fn gpt_control() -> Self {
        Self {
            layer_pattern: vec![LayerKind::Attention],
            moe_experts: 0,
            moe_top_k: 0,
            mtp_tokens: 0,
            adaptive_compute: false,
            quantization_aware: false,
            ..Self::mare_1()
        }
    }
}
