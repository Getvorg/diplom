from transformers import GPT2Config, GPT2LMHeadModel


def create_student():
    config = GPT2Config(
        vocab_size=50257,   
        n_positions=1024,
        n_ctx=1024,

        n_layer=4,          
        n_head=6,        
        n_embd=384       
    )

    model = GPT2LMHeadModel(config)
    return model
    
if __name__ == "__main__":
    model = create_student()

    print(model)
    print("Params:", sum(p.numel() for p in model.parameters()))

