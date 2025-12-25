export default class NanoModel {
    constructor(weights) {
        this.weights = weights;
    }

    static async load(url) {
        const response = await fetch(url);
        const weights = await response.json();
        return new NanoModel(weights);
    }

    relu(x) {
        return Math.max(0, x);
    }

    // Calcula el padding exacto de TensorFlow (same)
    calculatePadding(inputSize, stride, filterSize) {
        const outSize = Math.ceil(inputSize / stride);
        const neededInput = (outSize - 1) * stride + filterSize;
        const totalPadding = Math.max(0, neededInput - inputSize);
        const padStart = Math.floor(totalPadding / 2); 
        const padEnd = totalPadding - padStart;
        return { outSize, padStart, padEnd };
    }

    conv2d(input, kernel, bias) {
        const inHeight = input.length;
        const inWidth = input[0].length;
        const inDepth = input[0][0].length;
        
        const kH = 3; 
        const kW = 3;
        const outDepth = bias.length;
        const stride = 2;

        const pH = this.calculatePadding(inHeight, stride, kH);
        const pW = this.calculatePadding(inWidth, stride, kW);

        const outHeight = pH.outSize;
        const outWidth = pW.outSize;

        let output = new Array(outHeight).fill(0).map(() => 
                     new Array(outWidth).fill(0).map(() => 
                     new Array(outDepth).fill(0)));

        for (let y = 0; y < outHeight; y++) {
            for (let x = 0; x < outWidth; x++) {
                const startY = y * stride - pH.padStart;
                const startX = x * stride - pW.padStart;

                for (let d = 0; d < outDepth; d++) {
                    let sum = bias[d];
                    for (let ky = 0; ky < 3; ky++) {
                        for (let kx = 0; kx < 3; kx++) {
                            const iy = startY + ky;
                            const ix = startX + kx;
                            if (iy >= 0 && iy < inHeight && ix >= 0 && ix < inWidth) {
                                for (let id = 0; id < inDepth; id++) {
                                    sum += input[iy][ix][id] * kernel[ky][kx][id][d];
                                }
                            }
                        }
                    }
                    output[y][x][d] = this.relu(sum);
                }
            }
        }
        return output;
    }

    flatten(input) {
        const flat = [];
        for (let y = 0; y < input.length; y++) {
            for (let x = 0; x < input[0].length; x++) {
                for (let d = 0; d < input[0][0].length; d++) {
                    flat.push(input[y][x][d]);
                }
            }
        }
        return flat;
    }

    dense(input, weights, bias) {
        const output = new Array(bias.length).fill(0);
        for (let i = 0; i < output.length; i++) {
            let sum = bias[i];
            for (let j = 0; j < input.length; j++) {
                sum += input[j] * weights[j][i];
            }
            output[i] = sum;
        }
        return output;
    }

    softmax(arr) {
        const max = Math.max(...arr);
        const exps = arr.map(x => Math.exp(x - max));
        const sum = exps.reduce((a, b) => a + b, 0);
        return exps.map(x => x / sum);
    }

    predict(image2D) {
        // --- CORRECCIÓN: Validar dimensiones Verticales ---
        // Esperamos: Alto 48, Ancho 27
        if (image2D.length !== 48 || image2D[0].length !== 27) {
            console.warn(`Advertencia: Se esperaba 48x27, se recibió ${image2D.length}x${image2D[0].length}`);
        }

        // 1. Convertir a 3D [48][27][1]
        let x = image2D.map(row => row.map(val => [val]));

        // Ejecutar capas (la lógica conv2d se adapta sola a las nuevas medidas)
        x = this.conv2d(x, this.weights[0], this.weights[1]); // C1
        x = this.conv2d(x, this.weights[2], this.weights[3]); // C2
        x = this.conv2d(x, this.weights[4], this.weights[5]); // C3
        x = this.flatten(x);
        x = this.dense(x, this.weights[6], this.weights[7]);
        return this.softmax(x);
    }
}