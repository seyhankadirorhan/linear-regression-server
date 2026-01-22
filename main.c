#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <math.h>
#include <limits.h>


#define PORT_NUMBER 60000
#define MAX_SAMPLES 10000
#define MAX_FEATURES 100
#define STRING_BUFFER_LIMIT 100
// Önişleme ve Matris Çarpımı için iş parçacığı limiti
#define PREPROC_THREAD_LIMIT 128
#define COEFF_THREAD_LIMIT 128
// Matris tersi hesaplarken sıfıra yakın sayıları kontrol etmek için epsilon
#define GAUSS_EPSILON 1e-12 
// YENİ: Tekillik sorununu çözmek için Ridge Regularizasyon parametresi (lambda)
#define RIDGE_LAMBDA 1e-6 

#define DATASET_COUNT 3
const char *DATASET_FILES[DATASET_COUNT] = {
    "Housing.csv",
    "Student_Performance.csv",
    "multiple_linear_regression_dataset.csv"
};

// =================================================================
// STRUCT DEFINITIONS
// =================================================================

// Veri seti sütun tipi
typedef enum { NUMERIC, CATEGORICAL } AttributeType;

// Her bir özellik (kolon) için meta verileri tutar.
typedef struct {
    char name[STRING_BUFFER_LIMIT];
    AttributeType type;
    double x_min;
    double x_max;
    int is_target;
    int encoded_cols;     // Kodlamadan sonra matrise eklenecek sütun sayısı
    int raw_col_index;    // Ham verideki kolon indeksi
    int encoded_col_offset; // X_norm matrisindeki başlangıç sütun indeksi
} FeatureInfo;

// Matris çarpımı iş parçacığına argüman olarak geçirilecek yapı (ADIM 3)
typedef struct {
    int start_row;
    int end_row;
    double **A;
    double **B;
    double **C; // Sonuç matrisi (C = A x B)
    int rows_A;
    int cols_A;
    int cols_B;
} MatMulArgs;

// Tüm veri setini tutacak ana yapı
typedef struct {
    char filename[STRING_BUFFER_LIMIT];
    
    // Ham Veri
    char ***X_cat_raw; 
    double **X_num_raw;
    double *y_raw;        
    
    // Normalleştirilmiş Veri / Tasarım Matrisi
    double **X_norm;      // Sütun bazında (features x samples)
    double *y_norm;       
    
    FeatureInfo features[MAX_FEATURES];
    int num_samples;
    int num_raw_features; 
    int num_X_cols;       // Kodlamadan sonraki toplam kolon sayısı
    pthread_mutex_t min_max_mutex; 
    double *coefficients; // Final katsayılar vektörü Beta (M+1 x 1)
} Dataset;

// İş Parçacığına argüman olarak geçirilecek yapı (ADIM 2)
typedef struct {
    Dataset *ds;
    int feature_index; // İşlenecek sütunun (raw feature) indeksi (features dizisindeki index)
} ThreadArgs;

// Veri seti için global bellek
Dataset datasets[DATASET_COUNT] = {0};

// =================================================================
// FUNCTION PROTOTYPES
// =================================================================
int check_datasets();
int parse_csv(Dataset *ds);
void *handle_client(void *socket_desc);
void start_server();
void free_dataset_memory(Dataset *ds);

// İş Parçacığı Fonksiyonları (Adım 2)
void preprocess_dataset(Dataset *ds);
void *normalize_numeric_attribute(void *arg);
void *encode_categorical_attribute(void *arg);

// Matris İşlemleri ve Normal Denklem Fonksiyonları (Adım 3 & 4)
double **allocate_matrix(int rows, int cols);
void free_matrix(double **matrix, int rows);
double **transpose_X(Dataset *ds); 
void *matrix_multiply_thread(void *arg);
double **matrix_multiply(double **A, double **B, int rows_A, int cols_A, int rows_B, int cols_B);
double **inverse_matrix(double **A, int size);
void calculate_coefficients(Dataset *ds);

// Tahmin İş Akışı (ADIM 4)
void get_prediction_input(int sock, Dataset *ds); // YENİ: Tahmin fonksiyonu


// =================================================================
// CORE FUNCTIONS 
// =================================================================

/** Matris için bellek tahsis eder. */
double **allocate_matrix(int rows, int cols) {
    double **matrix = (double **)calloc(rows, sizeof(double *));
    if (!matrix) return NULL;

    for (int i = 0; i < rows; i++) {
        matrix[i] = (double *)calloc(cols, sizeof(double));
        if (!matrix[i]) {
            // Hata durumunda kısmi tahsisi temizle
            for (int j = 0; j < i; j++) free(matrix[j]);
            free(matrix);
            return NULL;
        }
    }
    return matrix;
}

/** Matrisi serbest bırakır. */
void free_matrix(double **matrix, int rows) {
    if (matrix) {
        for (int i = 0; i < rows; i++) {
            if (matrix[i]) free(matrix[i]);
        }
        free(matrix);
    }
}

/**
 * X_norm matrisinin transpozunu (X^T) hesaplar.
 */
double **transpose_X(Dataset *ds) {
    int rows_A = ds->num_X_cols;
    int cols_A = ds->num_samples;
    
    double **X_T = allocate_matrix(cols_A, rows_A);
    if (!X_T) return NULL;

    for (int i = 0; i < rows_A; i++) { 
        for (int j = 0; j < cols_A; j++) { 
            X_T[j][i] = ds->X_norm[i][j];
        }
    }
    return X_T;
}

/**
 * Matris çarpımının bir kısmını hesaplayan iş parçacığı fonksiyonu (C = A x B).
 */
void *matrix_multiply_thread(void *arg) {
    MatMulArgs *t_args = (MatMulArgs *)arg;
    
    // C matrisinin satırlarını döngüye al (A'nın satırları)
    for (int i = t_args->start_row; i < t_args->end_row; i++) {
        // C matrisinin sütunlarını döngüye al (B'nin sütunları)
        for (int j = 0; j < t_args->cols_B; j++) {
            double sum = 0.0;
            // İç çarpım (A'nın sütunları / B'nin satırları)
            for (int k = 0; k < t_args->cols_A; k++) {
                sum += t_args->A[i][k] * t_args->B[k][j];
            }
            t_args->C[i][j] = sum;
        }
    }
    pthread_exit(NULL);
}

/**
 * Matris A ve B'yi iş parçacıklı olarak çarpar ve sonucu döndürür (A x B).
 */
double **matrix_multiply(double **A, double **B, int rows_A, int cols_A, int rows_B, int cols_B) {
    if (cols_A != rows_B) {
        fprintf(stderr, "ERROR: Matris boyutları çarpım için uyumlu değil: (%d,%d) vs (%d,%d)\n",
                rows_A, cols_A, rows_B, cols_B);
        return NULL;
    }

    int rows_C = rows_A;
    int cols_C = cols_B;

    double **C = allocate_matrix(rows_C, cols_C);
    if (C == NULL) return NULL;

    int num_threads = COEFF_THREAD_LIMIT;
    if (rows_C < num_threads) num_threads = rows_C; 

    pthread_t threads[COEFF_THREAD_LIMIT];
    MatMulArgs args[COEFF_THREAD_LIMIT];
    int rows_per_thread = rows_C / num_threads;
    int current_row = 0;

    for (int i = 0; i < num_threads; i++) {
        args[i].start_row = current_row;
        args[i].end_row = current_row + rows_per_thread;
        if (i == num_threads - 1) {
            args[i].end_row = rows_C; 
        }

        args[i].A = A;
        args[i].B = B;
        args[i].C = C;
        args[i].rows_A = rows_A;
        args[i].cols_A = cols_A;
        args[i].cols_B = cols_B;
        
        if (pthread_create(&threads[i], NULL, matrix_multiply_thread, &args[i]) != 0) {
            perror("Could not create matrix multiply thread");
            free_matrix(C, rows_C);
            return NULL; 
        }
        current_row = args[i].end_row;
    }

    for (int i = 0; i < num_threads; i++) {
        pthread_join(threads[i], NULL);
    }

    return C;
}

/**
 * Kare matrisin tersini Gauss-Jordan eliminasyon yöntemiyle hesaplar.
 */
double **inverse_matrix(double **A, int size) {
    if (size <= 0) return NULL;

    // Genişletilmiş matris ( [A | I] ) oluştur
    double **Aug = allocate_matrix(size, 2 * size);
    if (!Aug) return NULL;

    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            Aug[i][j] = A[i][j]; // Sol taraf: Matris A
        }
        Aug[i][i + size] = 1.0; // Sağ taraf: Birim matris I
    }

    // Gauss-Jordan Eliminasyonu
    for (int i = 0; i < size; i++) {
        // Pivot bulma ve satır değiştirme
        int pivot = i;
        for (int j = i + 1; j < size; j++) {
            if (fabs(Aug[j][i]) > fabs(Aug[pivot][i])) {
                pivot = j;
            }
        }
        if (pivot != i) {
            double *temp = Aug[i];
            Aug[i] = Aug[pivot];
            Aug[pivot] = temp;
        }

        // Matrisin tekil (Singular) olup olmadığını kontrol et
        if (fabs(Aug[i][i]) < GAUSS_EPSILON) {
            fprintf(stderr, "ERROR: XTX matrix is singular (determinant near zero). Cannot calculate inverse.\n");
            free_matrix(Aug, size);
            return NULL;
        }

        // Pivot satırı normalize et
        double pivot_val = Aug[i][i];
        for (int j = i; j < 2 * size; j++) {
            Aug[i][j] /= pivot_val;
        }

        // Diğer satırları sıfırla
        for (int j = 0; j < size; j++) {
            if (i != j) {
                double factor = Aug[j][i];
                for (int k = i; k < 2 * size; k++) {
                    Aug[j][k] -= factor * Aug[i][k];
                }
            }
        }
    }

    // Sonuç ters matrisi (Aug'un sağ yarısı) kopyala
    double **InvA = allocate_matrix(size, size);
    if (!InvA) {
        free_matrix(Aug, size);
        return NULL;
    }

    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            InvA[i][j] = Aug[i][j + size];
        }
    }

    free_matrix(Aug, size);
    return InvA;
}


/**
 * Normal denklemi kullanarak Lineer Regresyon katsayılarını hesaplar.
 * BETA = Inverse(XTX + lambda*I) * XTy (Ridge Regularization)
 */
void calculate_coefficients(Dataset *ds) {
    printf("\n--- Step 3: Calculating Regression Coefficients ---\n");
    
    // --- Hazırlık ---
    double **XTX = NULL;
    double **XTy = NULL;
    double **InvXTX = NULL;
    double **X_T_with_bias = NULL;
    double **X_with_bias = NULL;
    double **y_col_vec = NULL;
    int bias_cols = ds->num_X_cols + 1; // M+1 (Katsayı sayısı)

    // 1. Bias Sütunu Ekleme (X_with_bias = N x (M+1) )
    double **X_T_no_bias = transpose_X(ds);
    if (!X_T_no_bias) { fprintf(stderr, "ERROR: Transpoz işlemi başarısız.\n"); goto cleanup; }
    
    X_with_bias = allocate_matrix(ds->num_samples, bias_cols);
    if (!X_with_bias) { fprintf(stderr, "ERROR: Bias matrisi tahsisi başarısız.\n"); goto cleanup; }

    for (int i = 0; i < ds->num_samples; i++) {
        X_with_bias[i][0] = 1.0; 
        for (int j = 0; j < ds->num_X_cols; j++) {
            X_with_bias[i][j + 1] = X_T_no_bias[i][j];
        }
    }
    free_matrix(X_T_no_bias, ds->num_samples);

    // 2. X_with_bias'ın transpozunu al: X_T_with_bias ( (M+1) x N )
    X_T_with_bias = allocate_matrix(bias_cols, ds->num_samples);
    if (!X_T_with_bias) goto cleanup;

    for (int i = 0; i < bias_cols; i++) {
        for (int j = 0; j < ds->num_samples; j++) {
            X_T_with_bias[i][j] = X_with_bias[j][i];
        }
    }

    // --- KRİTİK ÇARPIMLAR (ADIM 3) ---

    // 3. X_T X hesaplama (XTX = (M+1) x (M+1) )
    printf("Calculating X_T * X...\n");
    XTX = matrix_multiply(X_T_with_bias, X_with_bias, bias_cols, ds->num_samples, ds->num_samples, bias_cols);
    if (!XTX) goto cleanup;
    printf("[OK] X_T * X matrix calculated. Size: %d x %d\n", bias_cols, bias_cols);
    
    // YENİ DÜZELTME: Ridge Regularizasyonunu Uygula: XTX = XTX + lambda * I
    printf("Applying Ridge Regularization (lambda=%.1e) to XTX...\n", RIDGE_LAMBDA);
    for (int i = 0; i < bias_cols; i++) {
        // Köşegen elemanlarına lambda eklenir
        XTX[i][i] += RIDGE_LAMBDA;
    }
    printf("[OK] Ridge Regularization applied.\n");

    // 4. X_T y hesaplama (XTy = (M+1) x 1 )
    printf("Calculating X_T * y...\n");
    y_col_vec = allocate_matrix(ds->num_samples, 1);
    if (!y_col_vec) goto cleanup;

    for (int i = 0; i < ds->num_samples; i++) {
        y_col_vec[i][0] = ds->y_norm[i];
    }
    
    XTy = matrix_multiply(X_T_with_bias, y_col_vec, bias_cols, ds->num_samples, ds->num_samples, 1);
    if (!XTy) goto cleanup;
    printf("[OK] X_T * y vector calculated. Size: %d x 1\n", bias_cols);

    // --- TERS MATRİS VE SONUÇ (ADIM 4) ---

    // 5. Ters Matris Hesaplama: Inverse(XTX + lambda*I)
    printf("Calculating Inverse(X_T * X + lambda*I) using Gauss-Jordan...\n");
    InvXTX = inverse_matrix(XTX, bias_cols);
    if (!InvXTX) { 
        fprintf(stderr, "ERROR: Inverse matrix calculation failed.\n");
        goto cleanup; 
    }
    printf("[OK] Inverse(X_T * X + lambda*I) matrix calculated. Size: %d x %d\n", bias_cols, bias_cols);

    // 6. Katsayı Hesaplama: Beta = InvXTX * XTy
    printf("Calculating coefficients Beta = Inverse(XTX + lambda*I) * XTy...\n");
    double **Beta_matrix = matrix_multiply(InvXTX, XTy, bias_cols, bias_cols, bias_cols, 1);
    if (!Beta_matrix) goto cleanup;
    printf("[OK] Coefficients calculated. Beta vector size: %d x 1\n", bias_cols);
    
    // Katsayıları ds->coefficients dizisine aktar
    ds->coefficients = (double *)calloc(bias_cols, sizeof(double));
    if (!ds->coefficients) { free_matrix(Beta_matrix, bias_cols); goto cleanup; }

    for(int i = 0; i < bias_cols; i++) {
        ds->coefficients[i] = Beta_matrix[i][0];
    }
    
    // Sonucu Ekrana Yazdır
    printf("\n--- Final Coefficients (Beta) ---\n");
    
    // DÜZELTME: Hedef değişkenin adını bul:
    const char *target_name = "TARGET"; // Default
    for (int i = 0; i < ds->num_raw_features; i++) {
        if (ds->features[i].is_target) {
            target_name = ds->features[i].name;
            break;
        }
    }

    // Ödev gereği katsayıları yazdır: Normalized equation
    // DÜZELTME: price_norm yerine target_name (örneğin income_norm) kullanıldı.
    printf("%s_norm =\n %.6f\n", target_name, ds->coefficients[0]);
    for (int i = 1; i < bias_cols; i++) {
        // Katsayı pozitifse '+' koy
        printf("%s %.4f * %s\n", 
               (ds->coefficients[i] >= 0.0) ? "+" : "-",
               fabs(ds->coefficients[i]), 
               ds->features[i-1].name);
    }
    printf("-----------------------------------\n");

    // Bellek Temizliği
cleanup:
    // Sadece geçici olarak kullanılan matrisleri temizle
    if (X_T_with_bias) free_matrix(X_T_with_bias, bias_cols);
    if (X_with_bias) free_matrix(X_with_bias, ds->num_samples);
    if (y_col_vec) free_matrix(y_col_vec, ds->num_samples);
    if (XTX) free_matrix(XTX, bias_cols);
    if (XTy) free_matrix(XTy, bias_cols);
    if (InvXTX) free_matrix(InvXTX, bias_cols);
    if (Beta_matrix) free_matrix(Beta_matrix, bias_cols);
}

/**
 * Kullanıcıdan yeni bir örnek için ham değerleri alır, normalize eder,
 * kodlar ve nihai normalize edilmiş giriş vektörünü kullanarak tahmini hesaplar.
 * (ADIM 4)
 */
void get_prediction_input(int sock, Dataset *ds) {
    if (!ds->coefficients) {
        send(sock, "ERROR: Coefficients not calculated. Model training failed.\n", 58, 0);
        return;
    }

    // 1. Yeni giriş vektörü için bellek tahsisi (Bias dahil: M+1)
    int input_size = ds->num_X_cols + 1;
    double *input_vector_norm = (double *)calloc(input_size, sizeof(double));
    if (!input_vector_norm) {
        send(sock, "ERROR: Memory allocation failed for input vector.\n", 50, 0);
        return;
    }

    input_vector_norm[0] = 1.0; // Bias (BETA[0] için)

    char buffer[STRING_BUFFER_LIMIT];
    char temp_buffer[STRING_BUFFER_LIMIT * 3];
    
    send(sock, "\n--- Enter new instance for prediction ---\n", 42, 0);

    // 2. Her bir öznitelik için kullanıcıdan girdi al
    for (int i = 0; i < ds->num_raw_features; i++) {
        FeatureInfo *f = &ds->features[i];
        
        // Target (price) sütununu atla
        if (f->is_target) continue;
        
        // Kullanıcıya giriş ister (min/max bilgisini de göster)
        if (f->type == NUMERIC) {
             snprintf(temp_buffer, sizeof(temp_buffer), "%s (xmin=%.0f xmax=%.0f): \n", 
                 f->name, f->x_min, f->x_max);
        } else {
             snprintf(temp_buffer, sizeof(temp_buffer), "%s (%s): \n", 
                 f->name, (strcmp(f->name, "furnishingstatus") == 0) ? "furnished, semi-furnished, unfurnished" : "yes/no");
        }
        send(sock, temp_buffer, strlen(temp_buffer), 0);
        
        // Girişi oku
        int read_size = recv(sock, buffer, sizeof(buffer) - 1, 0);
        if (read_size <= 0) break;
        buffer[read_size] = '\0';
        char *nl = strchr(buffer, '\n');
        if (nl) *nl = '\0';
        char *cr = strchr(buffer, '\r');
        if (cr) *cr = '\0';
        
        // 3. Değeri İşle: Normalizasyon veya Kodlama
        int start_col_index = f->encoded_col_offset + 1; // Beta dizininde 1 offset var

        if (f->type == NUMERIC) {
            // Nümerik: Normalizasyon uygula
            double raw_val = strtod(buffer, NULL);
            double range = f->x_max - f->x_min;
            double norm_val = 0.0;
            
            if (range < GAUSS_EPSILON) { 
                 send(sock, "WARNING: Feature is constant, normalized to 0.\n", 48, 0);
            } else {
                norm_val = (raw_val - f->x_min) / range;
            }
            
            // X_norm vektörüne yaz (Bias + 1 offset'i unutma)
            input_vector_norm[start_col_index] = norm_val;
            
        } else if (f->type == CATEGORICAL) {
            // Kategorik: Kodlama uygula

            // Örnek 1: yes/no -> 1/0
            if (f->encoded_cols == 1 && (strcmp(f->name, "mainroad") == 0 || strcmp(f->name, "guestroom") == 0 || 
                                         strcmp(f->name, "basement") == 0 || strcmp(f->name, "hotwaterheating") == 0 || 
                                         strcmp(f->name, "airconditioning") == 0 || strcmp(f->name, "prefarea") == 0 ||
                                         strcmp(f->name, "Extracurricular Activities") == 0)) // YENİ: Student_Performance.csv için ekle
            {
                // Binary (0/1) encoding is implicitly normalized
                double encoded_val = (strcmp(buffer, "yes") == 0 || strcmp(buffer, "Yes") == 0) ? 1.0 : 0.0;
                input_vector_norm[start_col_index] = encoded_val;
            }
            
            // Örnek 2: furnishingstatus (Ordinal Kodlama + Normalizasyon)
            else if (strcmp(f->name, "furnishingstatus") == 0) {
                double raw_val; 
                if (strcmp(buffer, "furnished") == 0) {
                    raw_val = 2.0;
                } else if (strcmp(buffer, "semi-furnished") == 0) {
                    raw_val = 1.0;
                } else if (strcmp(buffer, "unfurnished") == 0) {
                    raw_val = 0.0;
                } else {
                    raw_val = 0.0; // Unseen label, default to 0
                    send(sock, "WARNING: Unseen categorical label, mapped to 0 (unfurnished equivalent).\n", 74, 0);
                }
                
                // ZORUNLU KODLAMA SONRASI NORMALİZASYON:
                // Eğitimde (0, 2) aralığı kullanıldı, aynı min/max değerlerini kullanmalıyız.
                double range = f->x_max - f->x_min;
                double norm_val = 0.0;
                
                if (range < GAUSS_EPSILON) { 
                     // Should not happen for this feature
                } else {
                    norm_val = (raw_val - f->x_min) / range;
                }
                
                input_vector_norm[start_col_index] = norm_val;
            }
        }
    }

    // 4. Tahmini Yap: ŷ_norm = β0 + Σ βj xj_norm
    double y_norm_pred = 0.0;
    char *feature_names[input_size];
    
    // Bias ismini al
    feature_names[0] = strdup("Bias");
    
    // Özellik isimlerini al
    for (int i = 0; i < ds->num_X_cols; i++) {
        feature_names[i + 1] = strdup(ds->features[i].name);
    }
    
    // Tahmini hesapla
    send(sock, "\nNormalizing and Encoding New Input...\n", 39, 0);
    for (int j = 0; j < input_size; j++) {
        y_norm_pred += ds->coefficients[j] * input_vector_norm[j];

        // Debug çıktısı
        if (j == 0) {
            snprintf(temp_buffer, sizeof(temp_buffer), "Bias (1.00) * %.4f\n", ds->coefficients[j]);
        } else {
             // Verilen örnek çıktıya uymak için feature_names'i kullanıyoruz.
             snprintf(temp_buffer, sizeof(temp_buffer), "%s_norm (%.4f) * %.4f\n", 
                      feature_names[j], input_vector_norm[j], ds->coefficients[j]);
        }
        send(sock, temp_buffer, strlen(temp_buffer), 0);
    }

    // 5. Ters Normalizasyon: y = ŷ_norm * (ymax - ymin) + ymin
    FeatureInfo *target_f = NULL;
    for (int i = 0; i < ds->num_raw_features; i++) {
        if (ds->features[i].is_target) {
            target_f = &ds->features[i];
            break;
        }
    }

    double y_real_pred = y_norm_pred * (target_f->x_max - target_f->x_min) + target_f->x_min;
    
    // DÜZELTME: price yerine hedef değişken adını kullan.
    snprintf(temp_buffer, sizeof(temp_buffer), "\n--- %s PREDICTION RESULTS ---\n", target_f->name);
    send(sock, temp_buffer, strlen(temp_buffer), 0);
    
    snprintf(temp_buffer, sizeof(temp_buffer), "Predicted normalized target (y_norm): %.5f\n", y_norm_pred);
    send(sock, temp_buffer, strlen(temp_buffer), 0);
    
    snprintf(temp_buffer, sizeof(temp_buffer), "Reverse-normalizing target (y_real) [ymin=%.0f ymax=%.0f]: %.2f\n", 
             target_f->x_min, target_f->x_max, y_real_pred);
    send(sock, temp_buffer, strlen(temp_buffer), 0);
    send(sock, "----------------------------------\n", 34, 0);

    // Belleği temizle
    free(input_vector_norm);
    for (int i = 0; i < input_size; i++) {
        free(feature_names[i]);
    }
}


/**
 * Programın çalışması için gerekli olan tüm CSV dosyalarının varlığını kontrol eder.
 */
int check_datasets() {
    int all_present = 1;
    printf("--- 1. Dataset presence check ---\n");
    for (int i = 0; i < DATASET_COUNT; i++) {
        if (access(DATASET_FILES[i], F_OK) != 0) {
            fprintf(stderr, "ERROR: Dataset file \"%s\" not found! Check your working directory.\n", DATASET_FILES[i]);
            all_present = 0;
        } else {
            printf("[OK] File \"%s\" found.\n", DATASET_FILES[i]);
            strcpy(datasets[i].filename, DATASET_FILES[i]);
        }
    }
    printf("---------------------------------\n");
    return all_present;
}


/**
 * Basit bir string'i double'a güvenli bir şekilde dönüştürmeye çalışır.
 */
double safe_strtod(const char *str, int *is_numeric) {
    char *endptr;
    double val = strtod(str, &endptr);
    if (*str != '\0' && *endptr == '\0') {
        *is_numeric = 1;
        return val;
    } else {
        *is_numeric = 0;
        return 0.0; 
    }
}

/**
 * CSV dosyasını okur, kolon tiplerini belirler, belleği tahsis eder ve verileri yükler.
 */
int parse_csv(Dataset *ds) {
    printf("Reading file \"%s\"...\n", ds->filename);
    FILE *fp = fopen(ds->filename, "r");
    if (!fp) {
        perror("ERROR: Cannot open file");
        return 0;
    }

    char line_buffer[MAX_FEATURES * STRING_BUFFER_LIMIT];
    char *token;
    
    // 1. BAŞLIK SATIRI OKUMA (Kolon İsimleri ve Tipleri Belirleme)
    if (fgets(line_buffer, sizeof(line_buffer), fp) == NULL) {
        fprintf(stderr, "ERROR: CSV file is empty.\n");
        fclose(fp);
        return 0;
    }
    
    int col_index = 0;
    token = strtok(line_buffer, ",");
    while (token != NULL && col_index < MAX_FEATURES) {
        char *nl = strchr(token, '\n');
        if (nl) *nl = '\0';
        char *cr = strchr(token, '\r');
        if (cr) *cr = '\0';
        
        strncpy(ds->features[col_index].name, token, STRING_BUFFER_LIMIT - 1);
        ds->features[col_index].name[STRING_BUFFER_LIMIT - 1] = '\0';
        
        ds->features[col_index].type = CATEGORICAL;
        ds->features[col_index].is_target = 0;
        ds->features[col_index].encoded_cols = 1; 
        ds->features[col_index].raw_col_index = col_index;
        ds->features[col_index].encoded_col_offset = 0; 
        
        if (strcmp(ds->filename, "Housing.csv") == 0 && strcmp(ds->features[col_index].name, "price") == 0) {
            ds->features[col_index].is_target = 1;
        }
        // Student_Performance.csv için TARGET'ı manuel olarak belirle
        else if (strcmp(ds->filename, "Student_Performance.csv") == 0 && strcmp(ds->features[col_index].name, "Performance Index") == 0) {
            ds->features[col_index].is_target = 1;
        }
        // DÜZELTME: multiple_linear_regression_dataset.csv için TARGET'ı manuel olarak belirle (income)
        else if (strcmp(ds->filename, "multiple_linear_regression_dataset.csv") == 0 && strcmp(ds->features[col_index].name, "income") == 0) {
            ds->features[col_index].is_target = 1;
        }

        token = strtok(NULL, ",");
        col_index++;
    }
    ds->num_raw_features = col_index;

    // 2. SATIR SAYISINI BULMA
    long current_pos = ftell(fp);
    int row_count = 0;
    while (fgets(line_buffer, sizeof(line_buffer), fp) != NULL) {
        row_count++;
        if (row_count > MAX_SAMPLES) {
            fprintf(stderr, "ERROR: Maximum sample limit (%d) exceeded. Terminating.\n", MAX_SAMPLES);
            fclose(fp);
            return 0;
        }
    }
    ds->num_samples = row_count;
    fseek(fp, current_pos, SEEK_SET); 
    
    printf("%d rows loaded.\n", ds->num_samples);
    printf("%d columns detected.\n", ds->num_raw_features);

    // 3. DİNAMİK BELLEK TAHSİSİ (Ham Veri)
    if (ds->num_samples == 0 || ds->num_raw_features == 0) {
        fprintf(stderr, "ERROR: No data to process.\n");
        fclose(fp);
        return 0;
    }

    ds->X_num_raw = (double **)calloc(ds->num_raw_features, sizeof(double *));
    if (ds->X_num_raw == NULL) goto memory_error;

    for (int i = 0; i < ds->num_raw_features; i++) {
        ds->X_num_raw[i] = (double *)calloc(ds->num_samples, sizeof(double));
        if (ds->X_num_raw[i] == NULL) goto memory_error;
    }

    ds->y_raw = (double *)calloc(ds->num_samples, sizeof(double));
    if (ds->y_raw == NULL) goto memory_error;

    // 4. VERİ OKUMA VE TİP BELİRLEME
    int row = 0;
    while (fgets(line_buffer, sizeof(line_buffer), fp) != NULL && row < ds->num_samples) {
        token = strtok(line_buffer, ",");
        col_index = 0;
        while (token != NULL && col_index < ds->num_raw_features) {
            char *nl = strchr(token, '\n');
            if (nl) *nl = '\0';
            char *cr = strchr(token, '\r');
            if (cr) *cr = '\0';
            
            int is_numeric;
            double value = safe_strtod(token, &is_numeric);

            if (row == 0) {
                if (is_numeric) {
                    ds->features[col_index].type = NUMERIC;
                } else {
                    ds->features[col_index].type = CATEGORICAL;
                }
            } else if (ds->features[col_index].type == NUMERIC && !is_numeric) {
                ds->features[col_index].type = CATEGORICAL;
            }
            
            if (ds->features[col_index].is_target) {
                ds->y_raw[row] = value;
            } else if (ds->features[col_index].type == NUMERIC) {
                ds->X_num_raw[col_index][row] = value;
            } 
            
            token = strtok(NULL, ",");
            col_index++;
        }
        row++;
    }

    // Kategorik veriyi saklamak için X_cat_raw tahsisi
    ds->X_cat_raw = (char ***)calloc(ds->num_raw_features, sizeof(char **));
    if (ds->X_cat_raw == NULL) goto memory_error;

    for (int i = 0; i < ds->num_raw_features; i++) {
        if (ds->features[i].type == CATEGORICAL && !ds->features[i].is_target) {
            ds->X_cat_raw[i] = (char **)calloc(ds->num_samples, sizeof(char *));
            if (ds->X_cat_raw[i] == NULL) goto memory_error;
            for (int j = 0; j < ds->num_samples; j++) {
                ds->X_cat_raw[i][j] = (char *)calloc(STRING_BUFFER_LIMIT, sizeof(char));
                if (ds->X_cat_raw[i][j] == NULL) goto memory_error;
            }
        }
    }
    
    // Veri dosyasını başa sar ve kategorik string'leri X_cat_raw'a oku (çift okuma gerekli)
    fseek(fp, current_pos, SEEK_SET); 
    row = 0;
    while (fgets(line_buffer, sizeof(line_buffer), fp) != NULL && row < ds->num_samples) {
        token = strtok(line_buffer, ",");
        col_index = 0;
        while (token != NULL && col_index < ds->num_raw_features) {
            char *nl = strchr(token, '\n');
            if (nl) *nl = '\0';
            char *cr = strchr(token, '\r');
            if (cr) *cr = '\0';

            if (ds->features[col_index].type == CATEGORICAL && !ds->features[col_index].is_target) {
                strncpy(ds->X_cat_raw[col_index][row], token, STRING_BUFFER_LIMIT - 1);
                ds->X_cat_raw[col_index][row][STRING_BUFFER_LIMIT - 1] = '\0';
            }
            token = strtok(NULL, ",");
            col_index++;
        }
        row++;
    }


    printf("Column analysis:\n");
    for (int i = 0; i < ds->num_raw_features; i++) {
        const char *type_str = (ds->features[i].type == NUMERIC) ? "numeric" : "categorical";
        const char *target_str = (ds->features[i].is_target) ? " (TARGET)" : "";
        printf(" %s : %s%s\n", ds->features[i].name, type_str, target_str);
    }
    
    pthread_mutex_init(&ds->min_max_mutex, NULL);

    fclose(fp);
    return 1;

memory_error:
    fprintf(stderr, "FATAL: Memory allocation failed during CSV parsing.\n");
    free_dataset_memory(ds); 
    fclose(fp);
    return 0;
}

/**
 * Dataset yapısının dinamik olarak tahsis edilmiş tüm belleğini serbest bırakır.
 */
void free_dataset_memory(Dataset *ds) {
    // Ham veriyi temizle
    for (int i = 0; i < ds->num_raw_features; i++) {
        if (ds->X_num_raw && ds->X_num_raw[i]) free(ds->X_num_raw[i]);
        
        if (ds->X_cat_raw && ds->X_cat_raw[i]) {
            for (int j = 0; j < ds->num_samples; j++) {
                if (ds->X_cat_raw[i][j]) free(ds->X_cat_raw[i][j]);
            }
            free(ds->X_cat_raw[i]);
        }
    }
    if (ds->X_num_raw) free(ds->X_num_raw);
    if (ds->y_raw) free(ds->y_raw);
    
    // X_norm ve y_norm'u temizle (num_X_cols artık geçerli olmalı)
    if (ds->X_norm) {
        for (int i = 0; i < ds->num_X_cols; i++) {
            if (ds->X_norm[i]) free(ds->X_norm[i]);
        }
        free(ds->X_norm);
    }
    if (ds->y_norm) free(ds->y_norm);
    
    pthread_mutex_destroy(&ds->min_max_mutex);
    if (ds->coefficients) free(ds->coefficients); // Katsayıları temizle
    memset(ds, 0, sizeof(Dataset)); 
}


// =================================================================
// ADIM 2: İŞ PARÇACIKLI ÖNİŞLEME İÇİN GÜNCEL FONKSİYONLAR
// =================================================================

/**
 * Sayısal bir özniteliği min-max normalizasyonu ile işler ve X_norm/y_norm'a yazar.
 */
void *normalize_numeric_attribute(void *arg) {
    ThreadArgs *t_args = (ThreadArgs *)arg;
    Dataset *ds = t_args->ds;
    int col_index = t_args->feature_index;
    FeatureInfo *f = &ds->features[col_index];

    // 1. xmin ve xmax'i bul
    double x_min = INFINITY;
    double x_max = -INFINITY;
    
    double *data_ptr = (f->is_target) ? ds->y_raw : ds->X_num_raw[col_index];

    for (int i = 0; i < ds->num_samples; i++) {
        if (data_ptr[i] < x_min) x_min = data_ptr[i];
        if (data_ptr[i] > x_max) x_max = data_ptr[i];
    }
    
    // 2. xmin ve xmax'i sakla
    f->x_min = x_min;
    f->x_max = x_max;

    if (f->is_target) {
         printf("[Thread N%d] Normalizing %s (TARGET)... ymin=%.0f ymax=%.0f\n", 
                col_index + 1, f->name, f->x_min, f->x_max);
    } else {
        printf("[Thread N%d] Normalizing %s... xmin=%.0f xmax=%.0f\n", 
               col_index + 1, f->name, f->x_min, f->x_max);
    }

    // 3. Normalizasyonu uygula ve X_norm/y_norm'a yaz
    double range = x_max - x_min;

    // Sabit kolon kontrolü
    if (range < 1e-9) { 
        fprintf(stderr, "WARNING: Feature '%s' is constant (xmin=xmax=%.4f). Normalized to 0.\n", f->name, x_min);
    }

    for (int i = 0; i < ds->num_samples; i++) {
        double raw_val = data_ptr[i];
        double normalized_val;

        if (range < 1e-9) {
            normalized_val = 0.0; // Sabit özellik için 0
        } else {
            normalized_val = (raw_val - x_min) / range;
        }

        if (f->is_target) {
            // Hedef değişken (y_raw) için y_norm'a yaz
            ds->y_norm[i] = normalized_val;
        } else {
            // Tahmin değişkeni (X_num_raw) için X_norm'a yaz
            int target_col = f->encoded_col_offset;
            ds->X_norm[target_col][i] = normalized_val;
        }
    }
    
    pthread_exit(NULL);
}


/**
 * Kategorik bir özniteliği sayısal forma kodlar ve X_norm'a yazar.
 */
void *encode_categorical_attribute(void *arg) {
    ThreadArgs *t_args = (ThreadArgs *)arg;
    Dataset *ds = t_args->ds;
    int col_index = t_args->feature_index;
    FeatureInfo *f = &ds->features[col_index];
    
    char **raw_data = ds->X_cat_raw[col_index];
    int start_col = f->encoded_col_offset; 

    printf("[Thread C%d] %s: Encoding...\n", col_index + 1, f->name);

    // **********************************************
    // 1. encoded_cols'u belirle
    // **********************************************

    // Örnek 1: yes/no -> 1/0
    if (strcmp(f->name, "mainroad") == 0 || strcmp(f->name, "guestroom") == 0 || strcmp(f->name, "basement") == 0 ||
        strcmp(f->name, "hotwaterheating") == 0 || strcmp(f->name, "airconditioning") == 0 || 
        strcmp(f->name, "parking") == 0 || strcmp(f->name, "prefarea") == 0 || 
        strcmp(f->name, "Extracurricular Activities") == 0) // YENİ: Student_Performance.csv için ekle
    {
        printf(" -> 1/0 (yes/no)\n");
        f->encoded_cols = 1; 
    } 
    
    // Örnek 2: Housing.csv Özel Kural (furnishingstatus - Ordinal Kodlama)
    else if (strcmp(f->name, "furnishingstatus") == 0 && strcmp(ds->filename, "Housing.csv") == 0) {
        printf("[Thread C%d] furnishingstatus (SPECIAL RULE - Ordinal):\n", col_index + 1);
        printf(" furnished -> 2 | semi-furnished -> 1 | unfurnished -> 0\n");
        f->encoded_cols = 1; 
    }
    // Diğer kategorikler için One-Hot: f->encoded_cols'u category sayısına ayarla
    
    
    // **********************************************
    // 2. Veriyi X_norm'a yaz (YALNIZCA Pass 2'de)
    // **********************************************
    
    if (ds->X_norm != NULL) {
        
        // Örnek 1: yes/no -> 1/0 (YAZMA)
        if (f->encoded_cols == 1 && (strcmp(f->name, "mainroad") == 0 || strcmp(f->name, "guestroom") == 0 || 
                                     strcmp(f->name, "basement") == 0 || strcmp(f->name, "hotwaterheating") == 0 || 
                                     strcmp(f->name, "airconditioning") == 0 || strcmp(f->name, "parking") == 0 || 
                                     strcmp(f->name, "prefarea") == 0 ||
                                     strcmp(f->name, "Extracurricular Activities") == 0)) // YENİ: Student_Performance.csv için ekle
        {
            for (int i = 0; i < ds->num_samples; i++) {
                double encoded_val = (strcmp(raw_data[i], "yes") == 0 || strcmp(raw_data[i], "Yes") == 0) ? 1.0 : 0.0;
                ds->X_norm[start_col][i] = encoded_val;
            }
        } 
        
        // Örnek 2: furnishingstatus (YAZMA - DÜZELTİLMİŞ NORMALİZASYON)
        else if (strcmp(f->name, "furnishingstatus") == 0 && strcmp(ds->filename, "Housing.csv") == 0) {
            
            // ADIM 2.c: xmin ve xmax'i sakla. Kodlama 0, 1, 2 değerleri ürettiği için bu değerler kullanılacaktır.
            // Bu değerler thread'den bağımsız olduğu için mutex gerekmez.
            f->x_min = 0.0; 
            f->x_max = 2.0;

            double range = f->x_max - f->x_min;

            for (int i = 0; i < ds->num_samples; i++) {
                double raw_val;
                if (strcmp(raw_data[i], "furnished") == 0) {
                    raw_val = 2.0;
                } else if (strcmp(raw_data[i], "semi-furnished") == 0) {
                    raw_val = 1.0;
                } else { // unfurnished
                    raw_val = 0.0;
                }
                
                // ADIM 2.b: Min-max normalizasyonu uygula ve X_norm'a yaz
                // range 2.0 olduğu için 0'a yakınlık kontrolüne gerek yok.
                ds->X_norm[start_col][i] = (raw_val - f->x_min) / range;
            }
        }
        
        // One-Hot Yazma Mantığı buraya gelecektir
    }


    pthread_exit(NULL);
}


/**
 * Tüm veri seti üzerinde iş parçacıklı önişlemeyi (normalizasyon ve kodlama) yönetir.
 */
void preprocess_dataset(Dataset *ds) {
    
    // --- 1. GEÇİŞ: SADECE encoded_cols'u Belirlemek İçin Kategorik Kodlama ---
    pthread_t cat_threads_pass1[PREPROC_THREAD_LIMIT];
    ThreadArgs args[PREPROC_THREAD_LIMIT]; 
    int thread_count = 0;

    printf("\n--- Step 2.1: Determining Feature Dimensions (Pass 1) ---\n");
    for (int i = 0; i < ds->num_raw_features; i++) {
        if (ds->features[i].type == CATEGORICAL && !ds->features[i].is_target) {
            if (thread_count >= PREPROC_THREAD_LIMIT) break;
            
            args[thread_count].ds = ds;
            args[thread_count].feature_index = i;
            
            if (pthread_create(&cat_threads_pass1[thread_count], NULL, encode_categorical_attribute, &args[thread_count]) != 0) {
                 perror("Could not create categorical encoding thread (Pass 1)");
            }
            thread_count++;
        }
    }
    // Pass 1'i Bekle
    for (int i = 0; i < thread_count; i++) {
        pthread_join(cat_threads_pass1[i], NULL);
    }
    printf("[OK] Pass 1 completed. Encoded column sizes determined.\n");

    // --- 2. X_norm Sütun Sayısını Belirle ve Ofsetleri Hesapla ---
    ds->num_X_cols = 0;
    int current_offset = 0;
    for (int i = 0; i < ds->num_raw_features; i++) {
        if (!ds->features[i].is_target) {
            ds->features[i].encoded_col_offset = current_offset; 
            current_offset += ds->features[i].encoded_cols;
            ds->num_X_cols += ds->features[i].encoded_cols;
        }
    }

    printf("\nBuilding normalized feature matrix X_norm (%d columns) and target y_norm...\n", ds->num_X_cols);
    
    // 3. X_norm ve y_norm için bellek tahsisi
    ds->X_norm = (double **)calloc(ds->num_X_cols, sizeof(double *));
    if (ds->X_norm == NULL) goto memory_error;

    for (int i = 0; i < ds->num_X_cols; i++) {
        ds->X_norm[i] = (double *)calloc(ds->num_samples, sizeof(double));
        if (ds->X_norm[i] == NULL) goto memory_error;
    }
    
    ds->y_norm = (double *)calloc(ds->num_samples, sizeof(double));
    if (ds->y_norm == NULL) goto memory_error;
    

    // --- 4. GEÇİŞ: X_norm'a Yazmak İçin Thread'leri Başlat (Pass 2) ---
    pthread_t norm_threads[PREPROC_THREAD_LIMIT];
    thread_count = 0; // Sayacı sıfırla

    printf("\n--- Step 2.2: Data Normalization and Writing (Pass 2) ---\n");
    
    // Sayısal (Normalization) ve Hedef thread'leri başlat
    for (int i = 0; i < ds->num_raw_features; i++) {
        if (ds->features[i].type == NUMERIC || ds->features[i].is_target) {
            if (thread_count >= PREPROC_THREAD_LIMIT) break;
            
            args[thread_count].ds = ds;
            args[thread_count].feature_index = i; 
            
            if (pthread_create(&norm_threads[thread_count], NULL, normalize_numeric_attribute, &args[thread_count]) != 0) {
                perror("Could not create numeric normalization thread (Pass 2)");
            }
            thread_count++;
        }
    }
    
    // Kategorik (Encoding) thread'leri tekrar başlat 
    for (int i = 0; i < ds->num_raw_features; i++) {
        if (ds->features[i].type == CATEGORICAL && !ds->features[i].is_target) {
            if (thread_count >= PREPROC_THREAD_LIMIT) break;
            
            args[thread_count].ds = ds;
            args[thread_count].feature_index = i;
            
            if (pthread_create(&norm_threads[thread_count], NULL, encode_categorical_attribute, &args[thread_count]) != 0) {
                 perror("Could not re-create categorical encoding thread (Pass 2)");
            }
            thread_count++;
        }
    }
    
    // TÜM PASS 2 Thread'lerini Bekle
    for (int i = 0; i < thread_count; i++) {
        pthread_join(norm_threads[i], NULL);
    }
    printf("[OK] All Pass 2 threads completed. X_norm and y_norm filled.\n");

    return;

memory_error:
    fprintf(stderr, "FATAL: Memory allocation failed during preprocessing.\n");
    exit(EXIT_FAILURE);
}


// =================================================================
// SOCKET & MAIN FUNCTIONS 
// =================================================================

/**
 * Bağlantıyı kabul eden iş parçacığı fonksiyonu.
 */
void *handle_client(void *socket_desc) {
    int sock = *(int*)socket_desc;
    free(socket_desc);
    
    char buffer[STRING_BUFFER_LIMIT * 2];
    int read_size;
    
    send(sock, "WELCOME TO PRICE PREDICTION SERVER\n", 35, 0);
    send(sock, "Enter CSV file name to load (e.g., Housing.csv): \n", 50, 0);

    read_size = recv(sock, buffer, sizeof(buffer) - 1, 0);
    if (read_size > 0) {
        buffer[read_size] = '\0';
        char *nl = strchr(buffer, '\n');
        if (nl) *nl = '\0';
        char *cr = strchr(buffer, '\r');
        if (cr) *cr = '\0';
        
        printf("Console: Client selected dataset: %s\n", buffer);
        
        int ds_index = -1;
        for (int i = 0; i < DATASET_COUNT; i++) {
            if (strcmp(buffer, datasets[i].filename) == 0) {
                ds_index = i;
                break;
            }
        }
        
        if (ds_index != -1) {
            if (datasets[ds_index].num_samples == 0) {
                
                send(sock, "Checking dataset...\n", 20, 0);
                char ok_msg[STRING_BUFFER_LIMIT + 20];
                snprintf(ok_msg, sizeof(ok_msg), "[OK] File \"%s\" found.\n", datasets[ds_index].filename);
                send(sock, ok_msg, strlen(ok_msg), 0);
                
                if (parse_csv(&datasets[ds_index])) {
                    char *success_msg = "Dataset loaded and analysis complete. Starting preprocessing...\n";
                    send(sock, success_msg, strlen(success_msg), 0);

                    // *** ADIM 2 ÇAĞRISI (Preprocess) ***
                    preprocess_dataset(&datasets[ds_index]);
                    
                    char final_msg[200];
                    snprintf(final_msg, sizeof(final_msg), 
                             "\n[STEP 2 OK] Preprocessing complete. X_norm matrix built with %d columns (features) and %d rows (samples).\n",
                             datasets[ds_index].num_X_cols, datasets[ds_index].num_samples);
                    send(sock, final_msg, strlen(final_msg), 0);

                    // *** ADIM 3 ÇAĞRISI (Katsayı Hesaplama) - Model Eğitimi ***
                    calculate_coefficients(&datasets[ds_index]); 

                    // Katsayılar başarılıysa, tahmin döngüsüne başla
                    if (datasets[ds_index].coefficients) {
                         char continue_pred[10];
                         do {
                             // *** ADIM 4 ÇAĞRISI (Tahmin) ***
                             get_prediction_input(sock, &datasets[ds_index]);

                             send(sock, "\nDo you want to continue? (Y/n): ", 32, 0);
                             int read_size = recv(sock, continue_pred, sizeof(continue_pred) - 1, 0);
                             if (read_size > 0) {
                                 continue_pred[read_size] = '\0';
                                 // Kullanıcı 'n' veya 'N' girerse çık
                                 if (strchr(continue_pred, 'n') || strchr(continue_pred, 'N')) {
                                     break;
                                 }
                             } else {
                                 break; // Bağlantı koptu
                             }
                         } while (1);
                    } else {
                        send(sock, "FATAL: Model training failed. Cannot proceed to prediction.\n", 60, 0);
                    }
                    
                } else {
                    send(sock, "ERROR: Failed to process the dataset.\n", 38, 0);
                }
            } else {
                // Dataset zaten yüklüyse doğrudan tahmine git (yalnızca tek bir client'ı desteklediği varsayılır)
                send(sock, "Dataset already loaded and trained. Starting prediction...\n", 58, 0);
            }
            
        } else {
            send(sock, "ERROR: Invalid dataset name or file not found in initial check.\n", 65, 0);
        }
    }
    
    send(sock, "Thank you for using PRICE PREDICTION SERVER! Good Bye!\n", 55, 0);
    close(sock);
    return 0;
}

/**
 * Server soketini kurar ve bağlantıları dinler.
 */
void start_server() {
    int master_socket, new_socket, c;
    struct sockaddr_in server;
    
    master_socket = socket(AF_INET, SOCK_STREAM, 0);
    if (master_socket == -1) {
        perror("FATAL: Could not create socket");
        exit(EXIT_FAILURE);
    }
    
    int opt = 1;
    setsockopt(master_socket, SOL_SOCKET, SO_REUSEADDR, (char *)&opt, sizeof(opt));

    server.sin_family = AF_INET;
    server.sin_addr.s_addr = INADDR_ANY; 
    server.sin_port = htons(PORT_NUMBER);

    if (bind(master_socket, (struct sockaddr *)&server, sizeof(server)) < 0) {
        perror("FATAL: Bind failed. Check if port is in use");
        exit(EXIT_FAILURE);
    }
    printf("\n--- Socket Initialization ---\n");
    printf("Server started on port %d. Waiting for connections (telnet localhost %d)...\n", PORT_NUMBER, PORT_NUMBER);
    
    listen(master_socket, 5);

    c = sizeof(struct sockaddr_in);
    while ((new_socket = accept(master_socket, (struct sockaddr *)&server, (socklen_t*)&c))) {
        printf("Console: Connection accepted.\n");
        
        pthread_t client_thread;
        int *new_sock = (int*) malloc(sizeof(int));
        *new_sock = new_socket;
        
        if (pthread_create(&client_thread, NULL, handle_client, (void*) new_sock) < 0) {
            perror("FATAL: Could not create client thread");
            free(new_sock);
        }
    }

    if (new_socket < 0) {
        perror("accept failed");
    }
}


// =================================================================
// MAIN FUNCTION
// =================================================================

int main() {
    // 1. Veri setlerini kontrol et (ADIM 1)
    if (!check_datasets()) {
        fprintf(stderr, "FATAL: One or more required CSV files are missing. Terminating.\n");
        return EXIT_FAILURE;
    }
    
    // 2. Server'ı başlat
    start_server();
    
    // Temizlik
    for (int i = 0; i < DATASET_COUNT; i++)
    {
        if (datasets[i].num_samples > 0) {
            free_dataset_memory(&datasets[i]);
        }
    }

    return EXIT_SUCCESS;
}