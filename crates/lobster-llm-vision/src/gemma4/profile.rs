//! Perfil opcional do encoder visual Gemma 4 via `LOBSTER_VISION_PROFILE=1`.
//!
//! O perfil é apenas informativo: acumula o tempo de cada etapa do encode e
//! imprime um resumo no stderr no final de cada imagem. Nada é medido quando a
//! variável não está ativa.

use std::sync::OnceLock;
use std::time::Instant;

/// Etapas medidas no encode de uma imagem.
#[derive(Clone, Copy)]
pub(super) enum Stage {
    Patch,
    Norm,
    QkvProj,
    QkvPrep,
    Attention,
    AttnOut,
    FfnProj,
    FfnMath,
    Pool,
    Projection,
}

/// Quantidade de etapas em [`Stage`].
pub(super) const STAGE_COUNT: usize = 10;

impl Stage {
    // Nome curto de cada etapa para o resumo do perfil.
    fn label(self) -> &'static str {
        match self {
            Self::Patch => "patch",
            Self::Norm => "norm",
            Self::QkvProj => "qkv_proj",
            Self::QkvPrep => "qkv_prep",
            Self::Attention => "attention",
            Self::AttnOut => "attn_out",
            Self::FfnProj => "ffn_proj",
            Self::FfnMath => "ffn_math",
            Self::Pool => "pool",
            Self::Projection => "projection",
        }
    }
}

/// Indica se o perfil detalhado do encoder está ativo.
pub(super) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LOBSTER_VISION_PROFILE")
            .map(|value| value != "0" && !value.is_empty())
            .unwrap_or(false)
    })
}

/// Acumulador de tempos por etapa de um encode.
pub(super) struct Profile {
    active: bool,
    totals: [f64; STAGE_COUNT],
    started: Option<(Stage, Instant)>,
}

impl Profile {
    /// Cria um acumulador; só mede quando o perfil está ativo.
    pub(super) fn new() -> Self {
        Self {
            active: enabled(),
            totals: [0.0; STAGE_COUNT],
            started: None,
        }
    }

    /// Marca o início de uma etapa (no-op quando o perfil está desligado).
    pub(super) fn start(&mut self, stage: Stage) {
        if self.active {
            self.started = Some((stage, Instant::now()));
        }
    }

    /// Encerra a etapa em andamento e acumula o tempo decorrido.
    pub(super) fn stop(&mut self) {
        if !self.active {
            return;
        }
        if let Some((stage, start)) = self.started.take() {
            let index = stage as usize;
            self.totals[index] += start.elapsed().as_secs_f64();
        }
    }

    /// Imprime o resumo das etapas quando o perfil está ativo.
    pub(super) fn report(&self, tokens: usize, patches: usize) {
        if !self.active {
            return;
        }
        let mut detail = String::new();
        let mut total = 0.0;
        for (index, stage) in [
            Stage::Patch,
            Stage::Norm,
            Stage::QkvProj,
            Stage::QkvPrep,
            Stage::Attention,
            Stage::AttnOut,
            Stage::FfnProj,
            Stage::FfnMath,
            Stage::Pool,
            Stage::Projection,
        ]
        .into_iter()
        .enumerate()
        {
            let seconds = self.totals[index];
            total += seconds;
            detail.push_str(&format!(" {}={:.3}s", stage.label(), seconds));
        }
        eprintln!("vision profile: patches={patches} tokens={tokens} total={total:.3}s |{detail}");
    }
}
