//! Testes de criação e acesso a tensores.

use lobster_core_tensor::{DType, F16, Shape, Tensor, TensorError};

#[test]
fn cria_tensor_f32_e_f16() {
    let shape = Shape::new(vec![2, 3]);
    let f32_tensor =
        Tensor::from_f32(shape.clone(), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).expect("tensor válido");
    assert_eq!(f32_tensor.dtype(), DType::F32);
    assert_eq!(f32_tensor.len(), 6);
    assert_eq!(f32_tensor.shape().dims(), &[2, 3]);
    assert_eq!(f32_tensor.as_f32().map(|data| data[4]), Some(5.0));
    assert_eq!(f32_tensor.get_f32(5), Some(6.0));
    assert_eq!(f32_tensor.get_f32(6), None);

    let data: Vec<F16> = [1.0, -2.0, 0.5].into_iter().map(F16::from_f32).collect();
    let f16_tensor = Tensor::from_f16(Shape::new(vec![3]), data).expect("tensor válido");
    assert_eq!(f16_tensor.dtype(), DType::F16);
    assert_eq!(f16_tensor.as_f32(), None);
    assert_eq!(f16_tensor.to_f32(), vec![1.0, -2.0, 0.5]);
}

#[test]
fn zeros_respeitam_forma_e_tipo() {
    let zeros = Tensor::zeros_f32(Shape::new(vec![2, 2])).expect("alocação");
    assert_eq!(zeros.as_f32(), Some(&[0.0; 4][..]));

    let zeros16 = Tensor::zeros_f16(Shape::new(vec![3])).expect("alocação");
    assert_eq!(zeros16.as_f16().map(|data| data.len()), Some(3));
    assert!(
        zeros16
            .as_f16()
            .is_some_and(|data| data.iter().all(|v| *v == F16::ZERO))
    );
}

#[test]
fn validacao_de_tamanho_e_overflow() {
    let mismatch = Tensor::from_f32(Shape::new(vec![2, 3]), vec![0.0; 5]);
    assert_eq!(
        mismatch,
        Err(TensorError::DataLengthMismatch {
            expected: 6,
            actual: 5
        })
    );

    let overflow = Shape::new(vec![usize::MAX, 2]).element_count();
    assert!(matches!(
        overflow,
        Err(TensorError::ElementCountOverflow { .. })
    ));
    let tensor = Tensor::zeros_f32(Shape::new(vec![usize::MAX, 2]));
    assert!(matches!(
        tensor,
        Err(TensorError::ElementCountOverflow { .. })
    ));
}

#[test]
fn acesso_mutavel_do_tipo_certo() {
    let mut tensor = Tensor::zeros_f32(Shape::new(vec![2])).expect("alocação");
    tensor.as_f32_mut().expect("F32")[1] = 3.0;
    assert_eq!(tensor.to_f32(), vec![0.0, 3.0]);
    assert!(tensor.as_f16_mut().is_none());

    let mut half = Tensor::zeros_f16(Shape::new(vec![2])).expect("alocação");
    half.as_f16_mut().expect("F16")[0] = F16::from_f32(1.5);
    assert_eq!(half.to_f32(), vec![1.5, 0.0]);
    assert!(half.as_f32_mut().is_none());
}

#[test]
fn forma_escalar_tem_um_elemento() {
    let scalar = Tensor::from_f32(Shape::new(Vec::<usize>::new()), vec![7.0]).expect("escalar");
    assert_eq!(scalar.len(), 1);
    assert_eq!(scalar.shape().rank(), 0);
}

#[test]
fn identificador_de_conteudo_muda_em_mutacao_e_reshape() {
    let mut tensor = Tensor::from_f32(Shape::new(vec![4]), vec![1.0, 2.0, 3.0, 4.0]).expect("t");
    let other = Tensor::from_f32(Shape::new(vec![4]), vec![1.0, 2.0, 3.0, 4.0]).expect("outro");
    assert_ne!(tensor.content_id(), other.content_id());

    let original = tensor.content_id();
    tensor.reshape(Shape::new(vec![2, 2])).expect("reshape");
    assert_eq!(tensor.content_id(), original, "reshape não muda o conteúdo");

    let clone = tensor.clone();
    assert_eq!(clone.content_id(), original, "clone compartilha o conteúdo");
    tensor.as_f32_mut().expect("F32")[0] = 9.0;
    assert_ne!(tensor.content_id(), original);
    assert_eq!(clone.content_id(), original, "mutação não invalida o clone");
    assert_eq!(tensor.as_f32().expect("F32")[0], 9.0);
    assert_eq!(clone.as_f32().expect("F32")[0], 1.0);
}

#[test]
fn reshape_mantem_dados_e_valida_tamanho() {
    let mut tensor = Tensor::from_f32(Shape::new(vec![4]), vec![1.0, 2.0, 3.0, 4.0]).expect("t");
    tensor
        .reshape(Shape::new(vec![2, 2]))
        .expect("reshape válido");
    assert_eq!(tensor.shape().dims(), &[2, 2]);
    assert_eq!(tensor.to_f32(), vec![1.0, 2.0, 3.0, 4.0]);

    let error = tensor.reshape(Shape::new(vec![3, 2]));
    assert_eq!(
        error,
        Err(TensorError::DataLengthMismatch {
            expected: 6,
            actual: 4
        })
    );
    assert_eq!(tensor.shape().dims(), &[2, 2], "forma preservada no erro");
}
