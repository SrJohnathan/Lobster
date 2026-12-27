//! Configuração do modelo `qwen4exp` lida e validada dos metadados GGUF.

use lobster_llm_gguf::GgufSet;

use crate::config::{Architecture, LlamaConfig, optional_f32, optional_u32, required_u32};
use crate::error::ModelError;

mod validate;

/// Parâmetros da atenção linear (delta net) de um modelo `qwen4exp`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Qwen4SsmConfig {
    /// Largura do kernel causal depthwise.
    pub conv_kernel: usize,
    /// Dimensão de cada cabeça de chave/valor.
    pub state_size: usize,
    /// Cabeças de chave.
    pub group_count: usize,
    /// Cabeças de valor (posto do passo de tempo).
    pub time_step_rank: usize,
    /// Dimensão interna da recorrência (`time_step_rank * state_size`).
    pub inner_size: usize,
}

/// Parâmetros do módulo PLE (embeddings por n-grama) quando declarado.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PleConfig {
    /// Camada linear que aplica o PLE.
    pub layer: usize,
    /// Tamanho do n-grama (2..=8).
    pub ngram_size: usize,
    /// Cabeças por tamanho de n-grama.
    pub heads_per_ngram: usize,
    /// Total de cabeças (`(ngram_size - 1) * heads_per_ngram`).
    pub n_heads: usize,
    /// Largura de cada linha da tabela PLE.
    pub head_dim: usize,
    /// Largura do kernel da conv dilatada.
    pub conv_kernel: usize,
    /// Token de EOS que reinicia a janela do hash.
    pub eos_token_id: u32,
    /// Token de imagem, quando o arquivo o declara.
    pub image_token_id: Option<u32>,
    /// Multiplicadores do hash por posição do n-grama.
    pub layer_multipliers: Vec<u64>,
    /// Linha inicial de cada cabeça na tabela PLE.
    pub head_offsets: Vec<u64>,
    /// Quantidade de linhas de cada cabeça.
    pub head_vocab_sizes: Vec<u64>,
}

/// Dimensões e hiperparâmetros validados de um modelo `qwen4exp`.
#[derive(Debug, Clone, PartialEq)]
pub struct Qwen4Config {
    /// Tamanho do vocabulário (`token_embd.weight`).
    pub n_vocab: usize,
    /// Total de blocos no arquivo, incluindo o bloco MTP.
    pub block_count: usize,
    /// Blocos MTP (`nextn_predict_layers`), ignorados por enquanto.
    pub nextn_predict_layers: usize,
    /// Blocos do tronco (`block_count - nextn_predict_layers`).
    pub n_layers: usize,
    /// Dimensão do embedding e das ativações residuais.
    pub n_embd: usize,
    /// Cabeças de query da atenção completa.
    pub n_heads: usize,
    /// Cabeças de chave/valor da atenção completa.
    pub n_kv_heads: usize,
    /// Dimensão de cada cabeça de atenção.
    pub head_dim: usize,
    /// Contexto máximo declarado (0 se ausente).
    pub context_length: usize,
    /// Epsilon do RMSNorm.
    pub rms_epsilon: f32,
    /// Base de frequência do RoPE.
    pub rope_theta: f32,
    /// Dimensões rotacionadas por cabeça.
    pub rope_dim: usize,
    /// Seções do IMRoPE (`[11, 11, 10, 0]` no modelo real).
    pub rope_sections: [usize; 4],
    /// `attention.recurrent_layers`: `true` nas camadas lineares.
    pub recurrent: Vec<bool>,
    /// `attention.compress_ratios`: 0 nas lineares, fator QSA nas completas.
    pub compress_ratios: Vec<usize>,
    /// Fator de compressão comum das camadas QSA (`> 1`).
    pub compress_ratio: usize,
    /// Especialistas roteados por camada MoE.
    pub n_expert: usize,
    /// Especialistas usados por token.
    pub n_expert_used: usize,
    /// Largura FFN de cada especialista roteado.
    pub expert_ff: usize,
    /// Largura FFN do especialista compartilhado.
    pub expert_shared_ff: usize,
    /// Parâmetros da atenção linear.
    pub ssm: Qwen4SsmConfig,
    /// Número de fluxos residuais das hyper-connections (`> 1`).
    pub hc_count: usize,
    /// Posto baixo das hyper-connections.
    pub hc_low_rank: usize,
    /// Cabeças do indexador QSA.
    pub indexer_head_count: usize,
    /// Dimensão da chave do indexador.
    pub indexer_key_length: usize,
    /// Orçamento de tokens do indexador (top-k).
    pub indexer_top_k: usize,
    /// Configuração PLE, quando o arquivo declara uma camada PLE.
    pub ple: Option<PleConfig>,
}

impl Qwen4Config {
    /// Lê e valida a configuração de um modelo `qwen4exp` a partir do `GgufSet`.
    ///
    /// Valida arquitetura, dimensões positivas, seções de RoPE, array de
    /// camadas recorrentes, razão de compressão QSA comum e divisora do
    /// top-k, parâmetros SSM, hyper-connections (`hc_count > 1`), indexador,
    /// faixas PLE sem sobreposição e camada PLE linear.
    ///
    /// # Errors
    ///
    /// Retorna erro para arquitetura diferente, metadado ausente ou com tipo
    /// inválido, dimensões inconsistentes ou tensor `token_embd` ausente.
    pub fn from_gguf(set: &GgufSet) -> Result<Self, ModelError> {
        let m = set.metadata();
        if m.get_str("general.architecture") != Some("qwen4exp") {
            return Err(ModelError::InvalidConfig("arquitetura esperada: qwen4exp"));
        }
        let n_embd = required_u32(m, "qwen4exp.embedding_length")? as usize;
        let block_count = required_u32(m, "qwen4exp.block_count")? as usize;
        let nextn = optional_u32(m, "qwen4exp.nextn_predict_layers")?.unwrap_or(0) as usize;
        let n_heads = required_u32(m, "qwen4exp.attention.head_count")? as usize;
        let n_kv_heads = required_u32(m, "qwen4exp.attention.head_count_kv")? as usize;
        let key_length = required_u32(m, "qwen4exp.attention.key_length")? as usize;
        let value_length = required_u32(m, "qwen4exp.attention.value_length")? as usize;
        let context_length = optional_u32(m, "qwen4exp.context_length")?.unwrap_or(0) as usize;
        let rms_epsilon =
            optional_f32(m, "qwen4exp.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6);
        let rope_theta = optional_f32(m, "qwen4exp.rope.freq_base")?.unwrap_or(10_000_000.0);
        let rope_dim = required_u32(m, "qwen4exp.rope.dimension_count")? as usize;
        if n_embd == 0
            || block_count == 0
            || nextn >= block_count
            || n_heads == 0
            || n_kv_heads == 0
            || n_heads % n_kv_heads != 0
            || key_length == 0
            || key_length != value_length
            || rope_dim == 0
            || rope_dim % 2 != 0
            || rope_dim > key_length
            || !rms_epsilon.is_finite()
            || rms_epsilon <= 0.0
            || !rope_theta.is_finite()
            || rope_theta <= 0.0
        {
            return Err(ModelError::InvalidConfig(
                "dimensões ou escalas Qwen4 inválidas",
            ));
        }
        let n_layers = block_count - nextn;
        let rope_sections = validate::rope_sections(m, rope_dim)?;
        let recurrent = validate::recurrent_layers(m, block_count, n_layers)?;
        let (compress_ratios, compress_ratio) =
            validate::compress_ratios(m, &recurrent, n_layers, block_count)?;
        let indexer_head_count = required_u32(m, "qwen4exp.attention.indexer.head_count")? as usize;
        let indexer_key_length = required_u32(m, "qwen4exp.attention.indexer.key_length")? as usize;
        let indexer_top_k = required_u32(m, "qwen4exp.attention.indexer.top_k")? as usize;
        if indexer_head_count == 0
            || indexer_key_length == 0
            || indexer_key_length < rope_dim
            || indexer_top_k == 0
            || indexer_top_k % compress_ratio != 0
        {
            return Err(ModelError::InvalidConfig(
                "indexador QSA inválido ou top_k não divisível por compress_ratio",
            ));
        }
        let ssm = validate::ssm_config(m)?;
        let n_expert = required_u32(m, "qwen4exp.expert_count")? as usize;
        let n_expert_used = required_u32(m, "qwen4exp.expert_used_count")? as usize;
        let expert_ff = required_u32(m, "qwen4exp.expert_feed_forward_length")? as usize;
        let expert_shared_ff =
            required_u32(m, "qwen4exp.expert_shared_feed_forward_length")? as usize;
        if n_expert == 0
            || n_expert_used == 0
            || n_expert_used > n_expert
            || expert_ff == 0
            || expert_shared_ff == 0
        {
            return Err(ModelError::InvalidConfig("parâmetros MoE inválidos"));
        }
        let hc_count = required_u32(m, "qwen4exp.hyper_connection.count")? as usize;
        let hc_low_rank = required_u32(m, "qwen4exp.hyper_connection.low_rank")? as usize;
        let hc_dim = hc_count
            .checked_mul(n_embd)
            .ok_or(ModelError::InvalidConfig("dimensão HC excede usize"))?;
        if hc_count <= 1 || hc_low_rank == 0 || hc_low_rank > hc_dim {
            return Err(ModelError::InvalidConfig(
                "hyper-connections inválidas (count deve ser > 1)",
            ));
        }
        let ple = validate::ple_config(m, n_embd, block_count, &recurrent)?;
        let token_embd = set
            .find_tensor("token_embd.weight")
            .map(|(_, info)| info)
            .ok_or_else(|| ModelError::MissingTensor("token_embd.weight".to_owned()))?;
        let dims = token_embd.dims();
        if dims.len() != 2 || dims[0] != n_embd as u64 {
            return Err(ModelError::InvalidConfig(
                "token_embd.weight com dimensões incompatíveis com embedding_length",
            ));
        }
        let n_vocab = usize::try_from(dims[1])
            .map_err(|_| ModelError::InvalidConfig("vocabulário excede usize"))?;
        if n_vocab == 0 {
            return Err(ModelError::InvalidConfig("vocabulário vazio"));
        }
        Ok(Self {
            n_vocab,
            block_count,
            nextn_predict_layers: nextn,
            n_layers,
            n_embd,
            n_heads,
            n_kv_heads,
            head_dim: key_length,
            context_length,
            rms_epsilon,
            rope_theta,
            rope_dim,
            rope_sections,
            recurrent,
            compress_ratios,
            compress_ratio,
            n_expert,
            n_expert_used,
            expert_ff,
            expert_shared_ff,
            ssm,
            hc_count,
            hc_low_rank,
            indexer_head_count,
            indexer_key_length,
            indexer_top_k,
            ple,
        })
    }

    /// Resumo da configuração no formato comum [`LlamaConfig`].
    ///
    /// Runtime, CLI e servidor leem dimensões por esse resumo; os campos
    /// específicos do `qwen4exp` continuam disponíveis neste tipo. O `n_ffn`
    /// do resumo é a largura do especialista compartilhado, a única FFN densa
    /// do bloco.
    #[must_use]
    pub fn summary(&self) -> LlamaConfig {
        LlamaConfig {
            architecture: Architecture::Qwen4,
            n_vocab: self.n_vocab,
            n_embd: self.n_embd,
            n_layers: self.n_layers,
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            n_ffn: self.expert_shared_ff,
            context_length: self.context_length,
            rms_epsilon: self.rms_epsilon,
            rope_theta: self.rope_theta,
            rope_dim: self.rope_dim,
        }
    }

    /// Indica se a camada é uma atenção linear (delta net).
    #[must_use]
    pub fn is_recurrent(&self, layer: usize) -> bool {
        self.recurrent.get(layer).copied().unwrap_or(false)
    }

    /// Indica se a camada aplica o módulo PLE.
    #[must_use]
    pub fn is_ple(&self, layer: usize) -> bool {
        self.ple.as_ref().is_some_and(|ple| ple.layer == layer)
    }
}
